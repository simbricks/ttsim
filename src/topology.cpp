// SPDX-FileCopyrightText: (c) 2025-2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The compiled-in systems: a config's chip count selects a product, whose tables give each chip its identity and the
// peers of its eth tiles (ttsim_compiled_topology_init).
#include "sim.h"
#include "topology.h"

static uint32_t logical_harvesting_mask(uint32_t chip_id) {
    TTSIM_ASSERT(chip_id < g_num_chips);
#if TT_ARCH_VERSION == 0
    static constexpr uint32_t N150[] = {0x40};
    static constexpr uint32_t N300[] = {0x41, 0x05};
    static constexpr uint32_t T3000[] = {0x220, 0x201, 0x280, 0x201, 0x240, 0x201, 0x201, 0x210};
    switch (g_num_chips) {
        case 1: return N150[chip_id];
        case 2: return N300[chip_id];
        case 8: return T3000[chip_id];
        case 32: return 0; // WH Galaxy
        default: TTSIM_ERROR(ConfigurationError, "unsupported Wormhole topology: num_chips=%d", g_num_chips);
    }
#else
    static constexpr uint32_t P150[] = {0xC0};
    static constexpr uint32_t P300[] = {0x2080, 0x110};
    static constexpr uint32_t QUIETBOX_2[] = {0x201, 0x12, 0x300, 0x900};
    static constexpr uint32_t LOUDBOX[] = {0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80}; // blackhole_8xP150.yaml
    static constexpr uint32_t BH_GALAXY[] = {
        0x40,  0x80, 0x200,  0x2000, 0x20,   0x20,  0x4,   0x1,
        0x8,   0x1,  0x800,  0x2,    0x20,   0x200, 0x800, 0x8,
        0x2,   0x4,  0x20,   0x2,    0x1000, 0x40,  0x200, 0x20,
        0x100, 0x10, 0x2000, 0x4,    0x80,   0x100, 0x100, 0x20};
    switch (g_num_chips) {
        case 1: return P150[chip_id];
        case 2: return P300[chip_id];
        case 4: return QUIETBOX_2[chip_id];
        case 8: return LOUDBOX[chip_id];
        case 32: return BH_GALAXY[chip_id];
        default: TTSIM_ERROR(ConfigurationError, "unsupported Blackhole topology: num_chips=%d", g_num_chips);
    }
#endif
}

static uint64_t board_id(uint32_t chip_id) {
#if TT_ARCH_VERSION == 0
    switch (g_num_chips) {
        case 1: return (uint64_t(0x180) << 32) | 1; // N150
        case 32: return (uint64_t(0x350) << 32) | 1; // WH Galaxy
        default: {
            constexpr uint64_t N300_BOARD_ID = uint64_t(0x01000146) << 32 | 0x118320AE;
            uint32_t serial_offset = (g_num_chips > g_num_mmio_chips) ? (chip_id % g_num_mmio_chips) : 0;
            return N300_BOARD_ID + serial_offset;
        }
    }
#else
    switch (g_num_chips) {
        case 1: return (uint64_t(0x400) << 32) | 1; // P150
        case 4: return ((uint64_t(0x440) << 32) | 1) + (chip_id / 2); // QuietBox 2: two P300 cards
        case 8: return (uint64_t(0x400) << 32) | (1 + chip_id); // LoudBox: eight P150 cards
        case 32: return (uint64_t(0x470) << 32) | 1; // BH Galaxy
        default: return (uint64_t(0x440) << 32) | 1; // P300
    }
#endif
}

static uint32_t asic_location(uint32_t chip_id) {
#if TT_ARCH_VERSION == 0
    switch (g_num_chips) {
        case 32: return 1 + (chip_id / 4); // WH Galaxy: 1-based slot within the tray (see pci_device_from_bdf)
        default: return chip_id;
    }
#else
    switch (g_num_chips) {
        case 8: return 0; // each P150 card has one ASIC
        case 4: return 1 - (chip_id & 1);
        case 32: return 1 + (chip_id % 8); // BH Galaxy: 1-based slot within the tray (see pci_device_from_bdf)
        default: return chip_id;
    }
#endif
}

#if TT_ARCH_VERSION == 1
static uint32_t pcie_usage(uint32_t chip_id) {
    if (g_num_chips == 8) {
        return 1; // each P150 uses its PCIe0 endpoint
    } else if (g_num_chips <= 4) {
        return asic_location(chip_id) ? 4 : 1; // the P300's loc-1 ASIC owns the x4 link
    } else {
        return (chip_id & 1) ? 4 : 1;
    }
}
#endif

#if TT_ARCH_VERSION == 0
// The chip at a mesh coordinate (chip_x, chip_y), as a remote-queue command addresses it in sys_addr bits
// 48-53/54-59. Must match the cluster descriptor's chips: [x, y, ...] coords.
// n300 is a single row (id == chip_x); the 4x2 mesh (wh_x8/T3000) needs the 2-D grid.
static uint32_t chip_coord_to_id(uint32_t chip_x, uint32_t chip_y) {
    if (g_num_chips == 8) { // wh_x8 = T3000 4x2 mesh
        static constexpr uint8_t GRID[4][2] = {{4, 5}, {0, 1}, {2, 3}, {6, 7}};  // [chip_x][chip_y]
        return (chip_x < 4 && chip_y < 2) ? GRID[chip_x][chip_y] : g_num_chips;
    }
    return chip_y ? g_num_chips : chip_x; // n300: single row of chips, id == chip_x
}

static uint32_t chip_id_to_coord(uint32_t chip_id) {
    for (uint32_t chip_y = 0; chip_y < 64; chip_y++) {
        for (uint32_t chip_x = 0; chip_x < 64; chip_x++) {
            if (chip_coord_to_id(chip_x, chip_y) == chip_id) {
                return chip_x | (chip_y << 6);
            }
        }
    }
    TTSIM_UNREACHABLE("chip id has no matching coord %d", chip_id);
}
#endif

static ChipIdentity compiled_chip_identity(uint32_t chip_id) {
    ChipIdentity identity = {};
    identity.chip_id = chip_id;
    identity.board_id = board_id(chip_id);
    identity.asic_location = asic_location(chip_id);
    identity.harvesting_mask = logical_harvesting_mask(chip_id);
    identity.pcie = chip_id < g_num_mmio_chips;
#if TT_ARCH_VERSION == 0
    identity.mesh_coord = chip_id_to_coord(chip_id);
    identity.routing_disabled = (g_num_chips == 32); // 6U Galaxy
#else
    identity.pcie_usage = pcie_usage(chip_id);
#endif
    return identity;
}

// Fill in every chip's identity and eth peers from the tables of the compiled-in system
void ttsim_compiled_topology_init() {
    for (uint32_t chip_id = 0; chip_id < g_num_chips; chip_id++) {
        g_chips[chip_id].identity = compiled_chip_identity(chip_id);
    }
    for (const EthLink &link: eth_peer_table()) {
        const ChipIdentity &remote = g_chips[link.dst_chip].identity;
        EthPeer *p_peer = &g_chips[link.src_chip].eth_peers[link.src_tile];
        TTSIM_ASSERT(!p_peer->connected, "chip %d eth tile %d listed twice", link.src_chip, link.src_tile);
        p_peer->connected = true;
        p_peer->tile_id = link.dst_tile;
        p_peer->chip_id = remote.chip_id;
        p_peer->board_id = remote.board_id;
        p_peer->asic_location = remote.asic_location;
        p_peer->mesh_coord = remote.mesh_coord;
        p_peer->pcie = remote.pcie;
        p_peer->logical_eth_id = link.dst_tile;
#if TT_ARCH_VERSION == 1
        if (g_num_chips == 8) {
            // P150 base FW before 18.12 numbers logical channels after the four PCIe SerDes channels
            p_peer->logical_eth_id -= 4;
        }
#endif
    }
}
