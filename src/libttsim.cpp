// SPDX-FileCopyrightText: (c) 2025-2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// libttsim.so exposes the device's physical I/O interfaces (e.g. PCIE, Ethernet).  These
// symbols form a stable, binary-compatible API intended for long-term use; changes should
// be rare and should always correspond to physical ports/connectivity on the device.
// The API/ABI contract and compatibility policy are documented in docs/libttsim_api.md.
#include "sim.h"
#include "pcie.h"

#define API_EXPORT __attribute((visibility("default")))

// Host-float results are exact only under the default FP environment (RNE, no FTZ/DAZ, exceptions masked), which
// the host may have changed. Every entry point runs under it, and the host's environment is back in place whenever
// the host runs: on return and in the DMA callbacks.
#if defined(__x86_64__)
#include <xmmintrin.h>
using FpEnv = uint32_t; // MXCSR
static constexpr FpEnv DEFAULT_FPENV = 0x1F80;
static inline FpEnv fpenv_read() {
    return _mm_getcsr();
}
static inline void fpenv_write(FpEnv env) {
    _mm_setcsr(env);
}
#elif defined(__aarch64__)
struct FpEnv {
    uint64_t fpcr;
    uint64_t fpsr;
};
static constexpr FpEnv DEFAULT_FPENV = {0, 0};
static inline FpEnv fpenv_read() {
    FpEnv env;
    asm volatile("mrs %0, fpcr" : "=r"(env.fpcr) :: "memory");
    asm volatile("mrs %0, fpsr" : "=r"(env.fpsr) :: "memory");
    return env;
}
static inline void fpenv_write(FpEnv env) {
    asm volatile("msr fpcr, %0" :: "r"(env.fpcr) : "memory");
    asm volatile("msr fpsr, %0" :: "r"(env.fpsr) : "memory");
}
#elif defined(__riscv)
using FpEnv = uint32_t; // fcsr
static constexpr FpEnv DEFAULT_FPENV = 0;
static inline FpEnv fpenv_read() {
    FpEnv env;
    asm volatile("frcsr %0" : "=r"(env) :: "memory");
    return env;
}
static inline void fpenv_write(FpEnv env) {
    asm volatile("fscsr %0" :: "r"(env) : "memory");
}
#else
#error "unsupported host"
#endif

static FpEnv s_host_fpenv;

struct FpEnvGuard {
    FpEnvGuard() {
        s_host_fpenv = fpenv_read();
        fpenv_write(DEFAULT_FPENV);
    }
    ~FpEnvGuard() {
        fpenv_write(s_host_fpenv);
    }
};

static bool s_ttsim_running = false;
static void (*s_pfn_libttsim_pci_dma_mem_rd_bytes)(uint64_t paddr, void *p, uint32_t size);
static void (*s_pfn_libttsim_pci_dma_mem_wr_bytes)(uint64_t paddr, const void *p, uint32_t size);
static void (*s_pfn_libttsim_eth_tx_data)(uint32_t eth_tile, uint32_t dest_addr, const void *p, uint32_t size);
static void (*s_pfn_libttsim_eth_tx_reg_wr)(uint32_t eth_tile, uint32_t dest_addr, uint32_t data);
static bool s_chip_identity_set = false;

// A topology-free build has a single chip slot, which the runtime identity and eth peers describe
static ChipState *runtime_chip() {
    TTSIM_VERIFY(g_runtime_topology, ConfigurationError, "only a topology-free build (*_dist) takes its topology at runtime");
    return &g_chips[0];
}

// Check the runtime topology before the chip initializes from it
static void verify_runtime_topology() {
    const ChipState *p_chip = runtime_chip();
    TTSIM_VERIFY(s_chip_identity_set, ConfigurationError, "libttsim_set_chip_identity must be called before libttsim_init");
    for (uint32_t eth_tile = 0; eth_tile < std::size(p_chip->eth_peers); eth_tile++) {
        const EthPeer &peer = p_chip->eth_peers[eth_tile];
        if (!peer.connected) {
            continue;
        }
        TTSIM_VERIFY(s_pfn_libttsim_eth_tx_data, ConfigurationError,
            "eth peers need libttsim_set_eth_callbacks before libttsim_init");
        TTSIM_VERIFY(peer.chip_id != p_chip->identity.chip_id, ConfigurationError,
            "eth_tile=%d is linked to its own chip (chip_id=%d)", eth_tile, peer.chip_id);
#if TT_ARCH_VERSION == 0
        TTSIM_VERIFY(peer.mesh_coord != p_chip->identity.mesh_coord, ConfigurationError,
            "eth_tile=%d: peer chip_id=%d has this chip's mesh coordinate", eth_tile, peer.chip_id);
#endif
    }
}

extern "C" API_EXPORT void libttsim_init() {
    FpEnvGuard fpenv_guard;
    TTSIM_VERIFY(!s_ttsim_running, ConfigurationError, "sim is already running");
    if (g_runtime_topology) {
        verify_runtime_topology();
    }
    ttsim_init();
    pcie_init();
    s_ttsim_running = true;
}

extern "C" API_EXPORT void libttsim_exit() {
    FpEnvGuard fpenv_guard;
    TTSIM_VERIFY(s_ttsim_running, ConfigurationError, "sim is not running");
    ttsim_exit();
    s_ttsim_running = false;
}

extern "C" API_EXPORT void libttsim_set_pci_dma_mem_callbacks(
    decltype(s_pfn_libttsim_pci_dma_mem_rd_bytes) pci_dma_mem_rd,
    decltype(s_pfn_libttsim_pci_dma_mem_wr_bytes) pci_dma_mem_wr
) {
    FpEnvGuard fpenv_guard;
    TTSIM_VERIFY(!s_ttsim_running, ConfigurationError, "sim is already running");
    s_pfn_libttsim_pci_dma_mem_rd_bytes = pci_dma_mem_rd;
    s_pfn_libttsim_pci_dma_mem_wr_bytes = pci_dma_mem_wr;
}

// Topology-free builds only, before libttsim_init: the chip's identity within its system
extern "C" API_EXPORT void libttsim_set_chip_identity(uint32_t chip_id, uint64_t board_id, uint32_t asic_location,
    uint32_t harvesting_mask, uint32_t pcie, uint32_t pcie_usage, uint32_t mesh_x, uint32_t mesh_y,
    uint32_t routing_disabled) {
    FpEnvGuard fpenv_guard;
    TTSIM_VERIFY(!s_ttsim_running, ConfigurationError, "sim is already running");
    ChipState *p_chip = runtime_chip();
    TTSIM_VERIFY(!s_chip_identity_set, ConfigurationError, "chip identity is already set");
    TTSIM_VERIFY((pcie <= 1) && (routing_disabled <= 1), ConfigurationError, "pcie=%d routing_disabled=%d",
        pcie, routing_disabled);
    TTSIM_VERIFY((mesh_x < 64) && (mesh_y < 64), ConfigurationError, "mesh_x=%d mesh_y=%d", mesh_x, mesh_y);
#if TT_ARCH_VERSION == 0
    // One harvesting bit per Tensix row; the PCIe usage telemetry is Blackhole's
    TTSIM_VERIFY(!(harvesting_mask >> 10), ConfigurationError, "harvesting_mask=0x%x", harvesting_mask);
    TTSIM_VERIFY(pcie_usage == 0, ConfigurationError, "pcie_usage=%d", pcie_usage);
#else
    // One harvesting bit per Tensix column; the eth fw mesh and its routing are Wormhole's
    TTSIM_VERIFY(!(harvesting_mask >> 14), ConfigurationError, "harvesting_mask=0x%x", harvesting_mask);
    TTSIM_VERIFY((mesh_x == 0) && (mesh_y == 0) && !routing_disabled, ConfigurationError,
        "mesh_x=%d mesh_y=%d routing_disabled=%d", mesh_x, mesh_y, routing_disabled);
#endif
    ChipIdentity *p_identity = &p_chip->identity;
    p_identity->chip_id = chip_id;
    p_identity->board_id = board_id;
    p_identity->asic_location = asic_location;
    p_identity->harvesting_mask = harvesting_mask;
    p_identity->pcie = pcie;
    p_identity->pcie_usage = pcie_usage;
    p_identity->mesh_coord = mesh_x | (mesh_y << 6);
    p_identity->routing_disabled = routing_disabled;
    s_chip_identity_set = true;
}

// Topology-free builds only, before libttsim_init: what the link of eth tile eth_tile reaches at its far end
extern "C" API_EXPORT void libttsim_set_eth_peer(uint32_t eth_tile, uint32_t remote_chip_id, uint32_t remote_eth_tile,
    uint64_t remote_board_id, uint32_t remote_asic_location, uint32_t remote_mesh_x, uint32_t remote_mesh_y,
    uint32_t remote_pcie, uint32_t remote_logical_eth_id) {
    FpEnvGuard fpenv_guard;
    TTSIM_VERIFY(!s_ttsim_running, ConfigurationError, "sim is already running");
    ChipState *p_chip = runtime_chip();
    TTSIM_VERIFY(eth_tile < std::size(p_chip->eth_peers), ConfigurationError, "eth_tile=%d", eth_tile);
    TTSIM_VERIFY(remote_eth_tile < std::size(p_chip->eth_peers), ConfigurationError, "remote_eth_tile=%d",
        remote_eth_tile);
    TTSIM_VERIFY(!p_chip->eth_peers[eth_tile].connected, ConfigurationError, "eth_tile=%d already has a peer", eth_tile);
    TTSIM_VERIFY(remote_pcie <= 1, ConfigurationError, "remote_pcie=%d", remote_pcie);
    TTSIM_VERIFY((remote_mesh_x < 64) && (remote_mesh_y < 64), ConfigurationError, "remote_mesh_x=%d remote_mesh_y=%d",
        remote_mesh_x, remote_mesh_y);
#if TT_ARCH_VERSION == 1
    TTSIM_VERIFY((remote_mesh_x == 0) && (remote_mesh_y == 0), ConfigurationError, "remote_mesh_x=%d remote_mesh_y=%d",
        remote_mesh_x, remote_mesh_y);
#endif
    EthPeer *p_peer = &p_chip->eth_peers[eth_tile];
    p_peer->connected = true;
    p_peer->tile_id = remote_eth_tile;
    p_peer->chip_id = remote_chip_id;
    p_peer->board_id = remote_board_id;
    p_peer->asic_location = remote_asic_location;
    p_peer->mesh_coord = remote_mesh_x | (remote_mesh_y << 6);
    p_peer->pcie = remote_pcie;
    p_peer->logical_eth_id = remote_logical_eth_id;
}

// Topology-free builds only, before libttsim_init: where the chip's eth links send, since their far ends run outside
// this library. The data callback's source is valid only for the duration of the call.
extern "C" API_EXPORT void libttsim_set_eth_callbacks(
    decltype(s_pfn_libttsim_eth_tx_data) eth_tx_data,
    decltype(s_pfn_libttsim_eth_tx_reg_wr) eth_tx_reg_wr
) {
    FpEnvGuard fpenv_guard;
    TTSIM_VERIFY(!s_ttsim_running, ConfigurationError, "sim is already running");
    runtime_chip();
    TTSIM_VERIFY(eth_tx_data && eth_tx_reg_wr, ConfigurationError, "both eth callbacks are required");
    s_pfn_libttsim_eth_tx_data = eth_tx_data;
    s_pfn_libttsim_eth_tx_reg_wr = eth_tx_reg_wr;
}

// Topology-free builds only, between libttsim_clock calls: data arriving over the link of eth tile eth_tile, as its
// peer sent it (eth_tx_data), into the tile's sram
extern "C" API_EXPORT void libttsim_eth_rx_data(uint32_t eth_tile, uint32_t dest_addr, const void *p, uint32_t size) {
    FpEnvGuard fpenv_guard;
    TTSIM_VERIFY(s_ttsim_running, ConfigurationError, "sim is not running");
    const ChipState *p_chip = runtime_chip();
    TTSIM_VERIFY((eth_tile < std::size(p_chip->eth_peers)) && p_chip->eth_peers[eth_tile].connected,
        ConfigurationError, "eth_tile=%d has no link", eth_tile);
    TTSIM_VERIFY(!(dest_addr & 15) && !(size & 15), ConfigurationError, "dest_addr=0x%x size=0x%x", dest_addr, size);
    TTSIM_VERIFY(in_bounds(dest_addr, size, ETH_SRAM_SIZE), ConfigurationError, "dest_addr=0x%x size=0x%x",
        dest_addr, size);
    eth_rx_data(eth_tile, dest_addr, p, size);
}

// Topology-free builds only, between libttsim_clock calls: a remote register write arriving over the link of eth tile
// eth_tile, as its peer sent it (eth_tx_reg_wr)
extern "C" API_EXPORT void libttsim_eth_rx_reg_wr(uint32_t eth_tile, uint32_t dest_addr, uint32_t data) {
    FpEnvGuard fpenv_guard;
    TTSIM_VERIFY(s_ttsim_running, ConfigurationError, "sim is not running");
    const ChipState *p_chip = runtime_chip();
    TTSIM_VERIFY((eth_tile < std::size(p_chip->eth_peers)) && p_chip->eth_peers[eth_tile].connected,
        ConfigurationError, "eth_tile=%d has no link", eth_tile);
    TTSIM_VERIFY(!(dest_addr & 3) && (dest_addr >= NOC_OVERLAY_BASE) && (dest_addr <= NOC_OVERLAY_LIMIT),
        ConfigurationError, "dest_addr=0x%x is not an overlay stream register", dest_addr);
    eth_rx_reg_wr(eth_tile, dest_addr, data);
}

// Map a bus/device/function tuple to an MMIO chip index, or g_num_mmio_chips if the slot is empty.
// An absent-but-well-formed BDF is not an error: hosts discover endpoints by probing empty slots.
static uint32_t pci_device_from_bdf(uint32_t bus_device_function) {
    // normally only 16 bits, but validate none above these are set
    TTSIM_VERIFY(!(bus_device_function >> 16), UndefinedBehavior, "bus_device_function=0x%x", bus_device_function);
    uint32_t function = bus_device_function & 7;
    uint32_t bdf_device = (bus_device_function >> 3) & 0x1F;
    uint32_t bus = (bus_device_function >> 8) & 0xFF;
    if (function) {
        return g_num_mmio_chips; // single-function endpoints; functions 1-7 are absent
    }
    if (g_num_chips == 32) {
        // Galaxy: chip N sits at the bus its cluster descriptor gives it. As on silicon,
        // each ASIC is its own PCI bus at device 0; the bus's high nibble is the tray and
        // its low nibble the 1-based ASIC slot. Every Galaxy chip is an MMIO chip.
        static constexpr uint8_t CHIP_BUS[32] = {
#if TT_ARCH_VERSION == 0
            0xC1, 0x41, 0x01, 0x81, 0xC2, 0x42, 0x02, 0x82,
            0xC3, 0x43, 0x03, 0x83, 0xC4, 0x44, 0x04, 0x84,
            0xC5, 0x45, 0x05, 0x85, 0xC6, 0x46, 0x06, 0x86,
            0xC7, 0x47, 0x07, 0x87, 0xC8, 0x48, 0x08, 0x88,
#else
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
            0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
            0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88,
            0xC1, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8,
#endif
        };
        TTSIM_ASSERT(g_num_mmio_chips == 32);
        for (uint32_t device = 0; device < 32; device++) {
            if ((bus == CHIP_BUS[device]) && (bdf_device == 0)) {
                return device;
            }
        }
        return g_num_mmio_chips;
    }
    return (bus == 0 && (bdf_device < g_num_mmio_chips)) ? bdf_device : g_num_mmio_chips;
}

extern "C" API_EXPORT uint32_t libttsim_pci_config_rd32(uint32_t bus_device_function, uint32_t offset) {
    FpEnvGuard fpenv_guard;
    TTSIM_VERIFY(s_ttsim_running, ConfigurationError, "sim is not running");
    TTSIM_VERIFY(!(offset & 3), UndefinedBehavior, "misaligned offset=0x%x", offset);
    uint32_t device = pci_device_from_bdf(bus_device_function);
    if (device >= g_num_mmio_chips) {
        return 0xFFFFFFFFu; // non-existent device
    }
    return pcie_config_rd32(device, offset);
}

extern "C" API_EXPORT void libttsim_pci_config_wr32(uint32_t bus_device_function, uint32_t offset, uint32_t data) {
    FpEnvGuard fpenv_guard;
    TTSIM_VERIFY(s_ttsim_running, ConfigurationError, "sim is not running");
    TTSIM_VERIFY(!(offset & 3), UndefinedBehavior, "misaligned offset=0x%x", offset);
    uint32_t device = pci_device_from_bdf(bus_device_function);
    TTSIM_VERIFY(device < g_num_mmio_chips, UndefinedBehavior, "bus_device_function=0x%x has no device",
        bus_device_function);
    pcie_config_wr32(device, offset, data);
}

// Route a host physical access to the owning MMIO device's chip, then translate within
// that device's BAR windows.
extern "C" API_EXPORT void libttsim_pci_mem_rd_bytes(uint64_t paddr, void *p, uint32_t size) {
    FpEnvGuard fpenv_guard;
    TTSIM_VERIFY(s_ttsim_running, ConfigurationError, "sim is not running");
    TTSIM_VERIFY(size, UndefinedBehavior, "size=%d", size);
    uint32_t device = pcie_device_from_paddr(paddr, size);
    uint32_t saved_chip_id = g_current_chip_id;
    ttsim_select_chip(device);
    pcie_mem_rd_bytes(paddr, p, size);
    ttsim_select_chip(saved_chip_id);
}

extern "C" API_EXPORT void libttsim_pci_mem_wr_bytes(uint64_t paddr, const void *p, uint32_t size) {
    FpEnvGuard fpenv_guard;
    TTSIM_VERIFY(s_ttsim_running, ConfigurationError, "sim is not running");
    TTSIM_VERIFY(size, UndefinedBehavior, "size=%d", size);
    uint32_t device = pcie_device_from_paddr(paddr, size);
    uint32_t saved_chip_id = g_current_chip_id;
    ttsim_select_chip(device);
    pcie_mem_wr_bytes(paddr, p, size);
    ttsim_select_chip(saved_chip_id);
}

void libttsim_pci_dma_mem_rd_bytes(uint64_t paddr, void *p, uint32_t size) {
    TTSIM_VERIFY(s_pfn_libttsim_pci_dma_mem_rd_bytes, ConfigurationError, "DMA read callback not installed");
    fpenv_write(s_host_fpenv);
    s_pfn_libttsim_pci_dma_mem_rd_bytes(paddr, p, size);
    s_host_fpenv = fpenv_read();
    fpenv_write(DEFAULT_FPENV);
}

void libttsim_pci_dma_mem_wr_bytes(uint64_t paddr, const void *p, uint32_t size) {
    TTSIM_VERIFY(s_pfn_libttsim_pci_dma_mem_wr_bytes, ConfigurationError, "DMA write callback not installed");
    fpenv_write(s_host_fpenv);
    s_pfn_libttsim_pci_dma_mem_wr_bytes(paddr, p, size);
    s_host_fpenv = fpenv_read();
    fpenv_write(DEFAULT_FPENV);
}

void libttsim_eth_tx_data(uint32_t eth_tile, uint32_t dest_addr, const void *p, uint32_t size) {
    TTSIM_ASSERT(s_pfn_libttsim_eth_tx_data);
    fpenv_write(s_host_fpenv);
    s_pfn_libttsim_eth_tx_data(eth_tile, dest_addr, p, size);
    s_host_fpenv = fpenv_read();
    fpenv_write(DEFAULT_FPENV);
}

void libttsim_eth_tx_reg_wr(uint32_t eth_tile, uint32_t dest_addr, uint32_t data) {
    TTSIM_ASSERT(s_pfn_libttsim_eth_tx_reg_wr);
    fpenv_write(s_host_fpenv);
    s_pfn_libttsim_eth_tx_reg_wr(eth_tile, dest_addr, data);
    s_host_fpenv = fpenv_read();
    fpenv_write(DEFAULT_FPENV);
}

// transitional: tt-umd still uses these where they are legal (see docs/libttsim_api.md)
extern "C" API_EXPORT void libttsim_tile_rd_bytes(uint32_t x, uint32_t y, uint64_t addr, void *p, uint32_t size) {
    FpEnvGuard fpenv_guard;
    TTSIM_ERROR_NOFMT(UnsupportedFunctionality);
}

// transitional: tt-umd still uses these where they are legal (see docs/libttsim_api.md)
extern "C" API_EXPORT void libttsim_tile_wr_bytes(uint32_t x, uint32_t y, uint64_t addr, const void *p, uint32_t size) {
    FpEnvGuard fpenv_guard;
    TTSIM_ERROR_NOFMT(UnsupportedFunctionality);
}

// The first busy T tile at or after tile_id, or NUM_T_TILES if none
static inline uint32_t next_busy_t_tile(uint32_t tile_id) {
    uint64_t mask = ~0ull << (tile_id % 64);
    for (uint32_t word = tile_id / 64; word < std::size(g_t_tiles_busy); word++, mask = ~0ull) {
        if (uint64_t busy = g_t_tiles_busy[word] & mask) {
            return 64 * word + __builtin_ctzll(busy);
        }
    }
    return NUM_T_TILES;
}

static bool t_tile_active(const TensixTile *p_tile) {
    uint32_t active = p_tile->rv32_cores_active;
    for (uint32_t tensix_id = 0; tensix_id < std::size(p_tile->tensix); tensix_id++) {
        active |= p_tile->tensix[tensix_id].inst_pipes_active;
        active |= p_tile->tensix[tensix_id].expand_pipes_active;
    }
    return active;
}

#define PAUSE_CLOCKS 256 // a core that executes PAUSE sits out the clocks up to the next multiple of this

static void resume_paused_cores() {
    for (uint32_t tile_id = 0; tile_id < NUM_T_TILES; tile_id++) {
        TensixTile *p_tile = &g_t_tiles[tile_id];
        if (p_tile->rv32_cores_paused) {
            p_tile->rv32_cores_active |= p_tile->rv32_cores_paused;
            p_tile->rv32_cores_paused = 0;
            ttsim_t_tile_set_busy(tile_id);
        }
    }
    g_chip->t_tile_cores_paused = false;
}

static void clock_current_chip() {
    if (g_chip->t_tile_cores_paused && !(g_clock % PAUSE_CLOCKS)) {
        resume_paused_cores();
    }
    // Idle tiles are skipped. The mask is reread after each tile, so a tile woken by a lower-numbered one is still
    // clocked this cycle.
    for (uint32_t tile_id = next_busy_t_tile(0); tile_id < NUM_T_TILES; tile_id = next_busy_t_tile(tile_id + 1)) {
        TensixTile *p_tile = &g_t_tiles[tile_id];
        // Hack: for simulator perf, we clock a tile repeatedly as long as it successfully executes at least one Tensix instruction
        for (;;) {
            for (uint32_t rv32_mask = p_tile->rv32_cores_active; rv32_mask; rv32_mask &= rv32_mask - 1) {
                uint32_t rv32_index = __builtin_ctz(rv32_mask);
                rv32_step(&p_tile->rv32[rv32_index]);
            }
            [[maybe_unused]] bool any_tensix = false;
            for (uint32_t tensix_id = 0; tensix_id < std::size(p_tile->tensix); tensix_id++) {
                TensixState *p_tensix = &p_tile->tensix[tensix_id];
                for (uint32_t pipe_mask = p_tensix->expand_pipes_active; pipe_mask; pipe_mask &= pipe_mask - 1) {
                    tensix_frontend_step(p_tensix, __builtin_ctz(pipe_mask));
                }
                for (uint32_t pipe_mask = p_tensix->inst_pipes_active; pipe_mask; pipe_mask &= pipe_mask - 1) {
                    uint32_t pipe = __builtin_ctz(pipe_mask);
                    uint32_t inst_rd_ptr = p_tensix->inst_rd_ptr[pipe];
                    if (inst_rd_ptr != p_tensix->inst_wr_ptr[pipe]) {
                        uint32_t inst = p_tensix->inst[pipe][inst_rd_ptr];
                        if (tensix_decode_and_execute(p_tensix, pipe, inst)) {
                            any_tensix = true;
                            p_tensix->inst_origin_count[pipe][p_tensix->inst_origin[pipe][inst_rd_ptr]]--;
                            inst_rd_ptr = (inst_rd_ptr + 1) % TENSIX_INST_FIFO_SIZE;
                            p_tensix->inst_rd_ptr[pipe] = inst_rd_ptr;
                            if (inst_rd_ptr == p_tensix->inst_wr_ptr[pipe]) {
                                p_tensix->inst_pipes_active &= ~(1 << pipe);
                            }
                        }
                    }
                }
            }
            if (!any_tensix) {
                break; // no Tensix instructions executed, bail out
            }
        }
        if (!t_tile_active(p_tile)) {
            g_t_tiles_busy[tile_id / 64] &= ~(1ull << (tile_id % 64));
        }
    }
    for (uint64_t rv32_mask = g_rv32_cores_active; rv32_mask; rv32_mask &= rv32_mask - 1) {
        uint32_t core_index = __builtin_ctzll(rv32_mask);
        uint32_t tile_id = core_index / RV32_CORES_PER_E_TILE;
        uint32_t rv32_index = core_index % RV32_CORES_PER_E_TILE;
        auto *p_hart = &g_e_tiles[tile_id].rv32[rv32_index];
        // Hack: for simulator perf, an eth core busy lately (its sram written to, or it issued a NOC or eth command)
        // takes several steps per clock, so relayed traffic doesn't wait on it; an idle one takes one
        uint32_t steps = (g_clock < g_e_tiles[tile_id].busy_until) ? ETH_BUSY_STEPS : 1;
        for (uint32_t i = 0; (i < steps) && ((g_rv32_cores_active >> core_index) & 1); i++) {
            rv32_step(p_hart);
        }
    }
}

extern "C" API_EXPORT void libttsim_clock(uint32_t n_clocks) {
    FpEnvGuard fpenv_guard;
    TTSIM_VERIFY(s_ttsim_running, ConfigurationError, "sim is not running");
    uint32_t saved_chip_id = g_current_chip_id;
    for (uint32_t i = 0; i < n_clocks; i++) {
        for (uint32_t chip_id = 0; chip_id < g_num_chips; chip_id++) {
            ttsim_select_chip(chip_id);
            clock_current_chip();
        }
        g_clock++; // single global timebase, advanced once per clock across all chips
    }
    ttsim_select_chip(saved_chip_id);
}
