# Post-integration host-stall workaround cleanup

Audited at `e2036e2011` (`main`, 2026-12-15). Several earlier optimizations reduced host-read stalls while Python still owned authoritative state and control flow by adding CPU shadow mirrors, CPU-pinned masks, and batched `.tolist()` packers. Execute this cleanup pass **after** Claude's host-boundary / GPU-slab refactor and Codex's Stages 1–2 merge onto `main`, so none of these mirrors remain beside device-resident slabs to cause state desync or stray host syncs.

## 1. CPU shadow mirrors & dual-bookkeeping caches *(retire as slabs move to GPU)*

* `Layers._cpu_buf_cache`, `_cpu_buf()`, `_record_cpu_buf()`, and `_host_view()` in [Layers.py](../../bin/Layers.py), along with mirrored CPU mutations in [SigmaPi4.py](../../bin/SigmaPi4.py), [Consolidation.py](../../bin/Consolidation.py), and [ConceptPlacement.py](../../bin/ConceptPlacement.py): replace with single brick-break host snapshots once sparse promotions execute only at brick breaks and in-brick reads stay on device.
* `Memory._trust_host_cache`, `_activity_host_cache`, and `_host_scalar_at()` in [Memory.py](../../bin/Memory.py): delete once LTM queries and lookups run directly on `ltm_store` device buffers.
* `ThoughtChunks._cached_rows()` and `_row_meta_host()` in [ThoughtChunks.py](../../bin/ThoughtChunks.py) and [EntryRead.py](../../bin/EntryRead.py): delete once STM metadata and thought selection remain on device.
* `Meaning.role_mask_flags()` / `_role_mask` 3-bool tuple shadows across [Meaning.py](../../bin/Meaning.py), [ThoughtStrata.py](../../bin/ThoughtStrata.py), [Thoughts.py](../../bin/Thoughts.py), and [ReferenceClose.py](../../bin/ReferenceClose.py).
* `BasicModel._PRIMED_LIST_CACHE` (`WeakKeyDictionary` mapping GPU tensors to Python `row_map` dicts) in [Models.py](../../bin/Models.py).

## 2. CPU-pinned model-state tensors *(move onto device slabs)*

* `ReferenceLedger.transient_ids` and `transient_used` in [ReferenceLedger.py](../../bin/ReferenceLedger.py) (plus per-sentence `pack_free_transient_ids()` host-to-device packing).
* `ShortTermMemory._thought_slot_live` in [Memory.py](../../bin/Memory.py) and `ThoughtStrata._live_mask` in [ThoughtStrata.py](../../bin/ThoughtStrata.py).
* `WhereRegistry._box_table_cpu` and `_box_tables` lazy device dictionary in [WhereRegistry.py](../../bin/WhereRegistry.py): store as a registered read-only device buffer rather than maintaining a CPU table + per-call device lookup.

## 3. Batched-`.tolist()` packing band-aids & guard bypasses *(delete with Python loops)*

* Concatenated `torch.cat(...).tolist()` host packers and `_base_ge_cache` / `_mem_ge_cache` in [ReferenceClose.py](../../bin/ReferenceClose.py), [ReferenceContext.py](../../bin/ReferenceContext.py), and [TemporaryPools.py](../../bin/TemporaryPools.py).
* `SentenceBoundary.detached` / `released` `object.__setattr__` `__post_init__` bypasses in [SentenceBoundary.py](../../bin/SentenceBoundary.py) (replaced cleanly by the deferred per-stream error bitmask and break packet).

## 4. Keep *(genuine GPU / algorithmic optimizations — do not strip)*

* `OrderContract` logarithmic path resolution ([OrderContract.py](../../bin/OrderContract.py)).
* `Layers._dense_products` single-`prod` forward/backward and `Layer._kept_gate` pure-GPU versioned cache ([Layers.py](../../bin/Layers.py)).
* `FieldProjection.reachable_rows` tensor propagation ([FieldProjection.py](../../bin/FieldProjection.py)).
* `Symbols._pool_field` and `_tiled_pool_vjp` sub-tiling ([Symbols.py](../../bin/Symbols.py)).
* `Salience.above` contiguous `torch.cond` branches ([Salience.py](../../bin/Salience.py)).

## Exit criterion

Zero legacy items from Sections 1–3 remain on hot in-brick paths, the zero-in-brick-host-read census gate passes (at most one break packet per brick break), `test/test_sentence_fullgraph_regions.py` passes 3/3, and the affected CPU and MPS `bf16` Inductor suites pass and are recorded in [Testing](../Testing.md).

## Device table follow-up (2026-12-16)

The named CPU shadow caches have been removed from the packed path. Selected Sigma reads physical placements and owner columns directly. The cold pair and role inspection methods materialize Python values on request. Feature forms read current weights, and field capacity uses a topology bound while reachability stays on device. Transient IDs and occupancy remain registered device buffers for allocation and checkpoint compatibility. The packed memory writer takes active and sound masks and appends in lane order. See [tests and limitations](../Testing.md#item-2-packed-training-and-metal-profile-2026-12-16).
