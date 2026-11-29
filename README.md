# Penguin Perfmodel - a simple and extensible uArch performance model for Atlas and other NPU architectures

Usage:

```
cargo run -- [program.bin] [--interlocked] [-o|--output trace.log] [--max-cycles N]
```

**Note**: If using --interlocked, no delays (aside from DMA waits) must be inserted for an optimal schedule. 


You can view an event trace [here](https://shioyadan.github.io/Konata/)


Timing and functional simulation are largely decoupled. Interaction arises from control flow changes and register-dependent scheduling constraints. For example, to determine if address ranges overlap and therefore whether instructions must stall, architectural state must be inspected. 

Issue rules and constraints are derived entirely by resource and data claims. The API is defined in `exu.rs` and is generally extensible/flexible. New resources and units can be added and adjusted by modifying `Resource`s and `Location`s. Instructions' requirements are then modeled as `Plan`, which are built as `Access`es to these objects.   