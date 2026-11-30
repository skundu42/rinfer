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
