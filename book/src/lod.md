# Level of Detail

Distance-based LOD selection with hysteresis helps reduce vertex load when shapes move farther from the camera.

## How It Works

1. Each frame, the camera distance to each instance or batch is measured against `LodConfig::thresholds`
2. Based on distance and `hysteresis`, an LOD level (0 to 4) and optional transition weight are computed (`LodResult`)
3. `InstancedStats::lod_distribution` reports how many visible instances fall into each detail level

## Configuration

```rust
# use bevy::prelude::*;
# use bevy_gradmesh::LodConfig;
# fn main() {}
fn configure_lod(mut commands: Commands) {
    let lod_config = LodConfig {
        // Distances where each level hands over to the next, nearest first
        thresholds: [5.0, 20.0, 50.0, 100.0],
        transition_width: 3.0, // Distance band used for LodResult::transition_weight
        hysteresis: 0.2,       // Prevents LOD flickering (0.0 to 1.0)
    };
    commands.insert_resource(lod_config);
}
```

## LOD Levels

| Level | Detail | Segments | Distance Range |
|-------|--------|----------|---------------|
| 4 | Extreme | 32 | 0 to `thresholds[0]` |
| 3 | High | 24 | `thresholds[0]` to `thresholds[1]` |
| 2 | Medium | 16 | `thresholds[1]` to `thresholds[2]` |
| 1 | Low | 12 | `thresholds[2]` to `thresholds[3]` |
| 0 | Minimal | 8 | beyond `thresholds[3]` |

## Statistics

Monitor LOD distribution each frame:

```rust
# use bevy::prelude::*;
# use bevy_gradmesh::InstancedStats;
# fn main() {}
fn log_stats(stats: Res<InstancedStats>) {
    info!("LOD distribution: {:?}", stats.lod_distribution);
    // Output: "LOD distribution: [12, 45, 230, 88, 125]"
}
```

*A receding field of batched spheres and capsules with `LodConfig`, frustum culling, and live `InstancedStats` telemetry. Run `cargo run --example lod_and_culling` to reproduce it.*

## Performance

Hysteresis prevents rapid LOD switching near distance thresholds, and frustum culling skips off-screen instances using Bevy's `Aabb` and `Frustum` primitives without per-frame heap allocations.
