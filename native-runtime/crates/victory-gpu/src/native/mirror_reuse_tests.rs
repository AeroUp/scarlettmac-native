//! A mirrored heap write reuses what an earlier one made (`VICTORY_MIRROR_REUSE`): the record is
//! read once, and texture and typed buffer views like ones made before are those objects, until
//! the texture or the pool buffer under them is made again.

use super::*;
use crate::native::memory::{PoolInfo, PoolObserver};
use victory_metal::mem::{Alias, page_size};
use victory_metal::metal::Metal;

fn host() -> NativeHost<Metal> {
    NativeHost::new(Metal::new().unwrap().with_view_reuse(true))
}

/// A pool the title sees at `alias` (what [`Alias`] maps twice).
fn pool(h: &NativeHost<Metal>, id: usize, mem: &Alias, at: usize) {
    let info = PoolInfo { id, base: mem.primary as usize, len: mem.len, memory_entry: None };
    h.memory().pool_created(&info);
    h.memory().mapped(at, mem.len, &info, 0);
}

/// A placed buffer view of `elements` R32_FLOAT elements (typed, stride 0) at `va`.
fn typed_view(va: u64, handle: u64) {
    let mut resource = [0u32; 14];
    resource[0] = 1; // buffer
    let mut d = [0u32; 16];
    (d[0], d[1], d[6]) = (41, 1, 64); // DXGI_FORMAT_R32_FLOAT, buffer, 64 elements
    (d[10], d[11]) = (va as u32, (va >> 32) as u32);
    crate::descriptor::create_placed_srv(std::ptr::null_mut(), &resource, &d, handle);
}

/// The record in slot `from` copied into slot `to` with plain stores, as the title copies them.
fn copy_record(start: u64, from: usize, to: usize) {
    // SAFETY: both are 32-byte slots of the test's own heap memory.
    unsafe {
        let (from, to) = (start + from as u64 * 32, start + to as u64 * 32);
        std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, 32);
    }
}

/// The record is read once, by a plain load, and remembered as the one decoded: a second read by
/// `mach_vm_read` cost more than the rest of a buffer view's mirror.
#[test]
fn a_mirror_reads_the_record_once_without_a_system_call() {
    if !mirror_reuse() {
        eprintln!("skipped: VICTORY_MIRROR_REUSE=0");
        return;
    }
    let h = host();
    let mem = Alias::new(4 * page_size().max(16384)).unwrap();
    pool(&h, 1, &mem, mem.alias as usize);
    let slots = vec![0u32; 8 * 4];
    let start = slots.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
    typed_view(mem.alias as u64, start);
    let before = super::super::SAFE_READS.with(|n| n.get());
    assert!(h.mirror(start).unwrap());
    let after = super::super::SAFE_READS.with(|n| n.get());
    assert_eq!(after, before, "the record was read again with a system call");
    let record: [u8; 12] = record_bytes(start);
    assert_eq!(heap.mirrored.borrow().get(&0), Some(&record));
    drop(slots);
}

fn record_bytes(handle: u64) -> [u8; 12] {
    // SAFETY: a slot of the test's heap memory.
    unsafe { (handle as *const [u8; 12]).read_unaligned() }
}

/// A texture view record copied to another entry (what the title does with its tables every
/// frame) shows the view made for the first: no new Metal texture. Once the host makes the
/// texture again under the same record, the entry gets a view of the new one.
#[test]
fn a_copied_texture_record_reuses_its_view_until_the_texture_is_made_again() {
    let h = host();
    let key = crate::resource::test_texture_at(0x5_0000_0000, (64, 64), 4, 28, 0, 0) as usize;
    let desc = TextureDesc { mips: 4, ..TextureDesc::d2(Format::Rgba8Unorm, 64, 64) };
    let first = h.texture(&desc).unwrap();
    h.register_texture(key, &first);
    let slots = vec![0u32; 8 * 4];
    let start = slots.as_ptr() as u64;
    let _heap = h.heap(HeapKind::Resource, start, 4).unwrap();
    // CreateShaderResourceView(texture, Texture2D, mips 1..3).
    let mut srv = [0u32; 10];
    (srv[0], srv[1], srv[4], srv[5]) = (28, 4, 1, 2);
    crate::descriptor::create_srv(std::ptr::null_mut(), key as _, &srv, start);
    h.backend.take_view_counts();
    assert!(h.mirror(start).unwrap());
    copy_record(start, 0, 1);
    copy_record(start, 0, 2);
    assert!(h.mirror(start + 32).unwrap() && h.mirror(start + 64).unwrap());
    assert_eq!(h.backend.take_view_counts()[..2], [2, 1], "[reused, made] texture views");

    // Released and made again (a texture the budget gave up, say): the same record names it.
    let again = h.texture(&desc).unwrap();
    h.register_texture(key, &again);
    drop(first);
    copy_record(start, 0, 3);
    assert!(h.mirror(start + 96).unwrap());
    assert_eq!(h.backend.take_view_counts()[..2], [0, 1], "a view of the texture made again");
    drop(slots);
}

/// A typed buffer view of the same elements is the view made before, in any entry; once the pool
/// under it is released and other memory is mapped at those addresses, the view is made anew over
/// the new pool's buffer.
#[test]
fn a_typed_view_is_reused_until_its_pool_is_remapped() {
    let h = host();
    let len = 4 * page_size().max(16384);
    let (one, two) = (Alias::new(len).unwrap(), Alias::new(len).unwrap());
    let at = one.alias as usize;
    pool(&h, 1, &one, at);
    let slots = vec![0u32; 8 * 4];
    let start = slots.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 4).unwrap();
    typed_view(at as u64, start);
    copy_record(start, 0, 1);
    let root = [Some(Root::Table(heap.clone(), 0))];
    let materialize = || h.materialize_typed_buffers(&root, None, None);
    h.backend.take_view_counts();
    assert!(h.mirror(start).unwrap() && h.mirror(start + 32).unwrap());
    materialize();
    assert_eq!(h.backend.take_view_counts()[2..], [1, 1], "[reused, made] typed views");
    // Mirrored again (the title wrote the record anew): still that view.
    assert!(h.mirror(start).unwrap());
    materialize();
    assert_eq!(h.backend.take_view_counts()[2..], [1, 0]);

    // The pool goes; another is mapped at the same title addresses.
    h.memory().pool_released(&PoolInfo { id: 1, base: one.primary as usize, len, memory_entry: None });
    pool(&h, 2, &two, at);
    assert!(h.mirror(start).unwrap() && h.mirror(start + 32).unwrap());
    materialize();
    let counts = h.backend.take_view_counts();
    assert_eq!(counts[2..], [1, 1], "one view over the new pool's buffer, then reused");
    drop(slots);
}
