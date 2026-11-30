use rinfer_core::{ComputeBackend, DType, Shape};
use rinfer_cpu::CpuBackend;
use rinfer_kv::{KvBlockPool, KvCacheManager};

#[test]
fn test_kv_prefix_cache_cow_and_lru() {
    let mut mgr = KvCacheManager::new(8, 4, true);

    // Seq 1: 9 tokens -> 2 full blocks (tokens 0..4, 4..8) + 1 partial block (token 8)
    let prompt1: Vec<u32> = (10..19).collect();
    let hit1 = mgr.allocate_sequence(1, &prompt1, None).unwrap();
    assert_eq!(hit1, 0);
    assert_eq!(mgr.stats().active_blocks, 3);

    // Fork Seq 1 -> Seq 2 (CoW shared blocks)
    mgr.fork_sequence(1, 2).unwrap();
    assert_eq!(mgr.stats().active_blocks, 3);

    // Append slot on Seq 2 -> triggers CoW on shared partial tail block!
    let (_slot, cow) = mgr.append_slot(2, None).unwrap();
    assert!(cow.is_some());
    assert_eq!(mgr.stats().active_blocks, 4);

    // Free Seq 1 and Seq 2 -> full sealed blocks move to evict_lru (warm APC), partial blocks to free_list
    mgr.free_sequence(1);
    mgr.free_sequence(2);
    assert_eq!(mgr.stats().active_blocks, 0);

    // Seq 3 shares first 8 tokens with Seq 1 -> must hit both full blocks (8 tokens!)
    let mut prompt3: Vec<u32> = (10..18).collect();
    prompt3.push(99);
    let hit3 = mgr.allocate_sequence(3, &prompt3, None).unwrap();
    assert_eq!(hit3, 8);
    assert!(mgr.stats().prefix_hit_rate() > 0.0);
}

#[test]
fn test_kv_swap_out_and_swap_in() {
    let cpu = CpuBackend::new();
    let mut pool = KvBlockPool::allocate(&cpu, 2, 4, 2, 4, 8, DType::F32).unwrap();
    let mut mgr = KvCacheManager::new(4, 4, true);

    let tokens: Vec<u32> = (1..=6).collect();
    mgr.allocate_sequence(42, &tokens, None).unwrap();
    let blk0 = mgr.get_sequence(42).unwrap().block_table[0] as usize;

    // Write known sentinel pattern into block 0
    let sentinel = cpu
        .from_host_bytes(
            bytemuck::cast_slice(&vec![7.5f32; 2 * 4 * 8]),
            Shape::from_dims(&[1, 2, 4, 8]),
            DType::F32,
        )
        .unwrap();
    let mut dst0 = pool.k_caches[0].slice_outer(blk0, blk0 + 1).unwrap();
    cpu.copy_tensor(&sentinel, &mut dst0).unwrap();

    // Swap out -> active_blocks drops to 0
    mgr.swap_out_sequence(42, &cpu, &pool).unwrap();
    assert_eq!(mgr.stats().active_blocks, 0);

    // Swap back in -> sentinel preserved!
    assert!(mgr.swap_in_sequence(42, &cpu, &mut pool).unwrap());
    assert_eq!(mgr.stats().active_blocks, 2);
    let restored_blk0 = mgr.get_sequence(42).unwrap().block_table[0] as usize;
    let restored = pool.k_caches[0]
        .slice_outer(restored_blk0, restored_blk0 + 1)
        .unwrap();
    let got: Vec<f32> = bytemuck::cast_slice(&cpu.copy_to_host(&restored).unwrap()).to_vec();
    assert_eq!(got, vec![7.5f32; 2 * 4 * 8]);
}

#[test]
fn test_m6_nvme_disk_kv_offload_spill_and_reload() {
    use rinfer_kv::DiskKvOffloader;

    let tmp_dir = std::env::temp_dir().join(format!("rinfer_kv_offload_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let cpu = CpuBackend::new();
    let mut pool = KvBlockPool::allocate(&cpu, 2, 2, 2, 4, 8, DType::F32).unwrap();
    let mut mgr = KvCacheManager::new(2, 4, true);
    mgr.set_disk_offloader(DiskKvOffloader::new(&tmp_dir, 64 * 1024 * 1024).unwrap());

    // Seq 1: 5 tokens (1 full block + 1 tail block -> uses all 2 RAM blocks)
    let seq1: Vec<u32> = vec![10, 11, 12, 13, 14];
    let hit1 = mgr
        .allocate_sequence_with_disk_offload(1, &seq1, None, &mut pool, &cpu)
        .unwrap();
    assert_eq!(hit1, 0);
    let blk1 = mgr.get_sequence(1).unwrap().block_table[0] as usize;
    let sentinel = cpu
        .from_host_bytes(
            bytemuck::cast_slice(&vec![42.25f32; 2 * 4 * 8]),
            Shape::from_dims(&[1, 2, 4, 8]),
            DType::F32,
        )
        .unwrap();
    let mut dst1 = pool.k_caches[0].slice_outer(blk1, blk1 + 1).unwrap();
    cpu.copy_tensor(&sentinel, &mut dst1).unwrap();
    mgr.free_sequence(1);

    // Seq 2: 8 tokens -> 2 blocks, forcing eviction & disk spill of Seq 1's sealed block!
    let seq2: Vec<u32> = vec![20, 21, 22, 23, 24, 25, 26, 27];
    mgr.allocate_sequence_with_disk_offload(2, &seq2, None, &mut pool, &cpu)
        .unwrap();
    assert!(mgr.disk_stats().spills >= 1, "expected >=1 disk spill");
    mgr.free_sequence(2);

    // Seq 3 reuses Seq 1's 4-token prefix -> must reload from NVMe disk & restore sentinel!
    let seq3: Vec<u32> = vec![10, 11, 12, 13, 99];
    let hit3 = mgr
        .allocate_sequence_with_disk_offload(3, &seq3, None, &mut pool, &cpu)
        .unwrap();
    assert_eq!(hit3, 4);
    assert!(mgr.disk_stats().hits >= 1, "expected >=1 disk hit");

    let blk3 = mgr.get_sequence(3).unwrap().block_table[0] as usize;
    let restored = pool.k_caches[0].slice_outer(blk3, blk3 + 1).unwrap();
    let got: Vec<f32> = bytemuck::cast_slice(&cpu.copy_to_host(&restored).unwrap()).to_vec();
    assert_eq!(got, vec![42.25f32; 2 * 4 * 8]);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
