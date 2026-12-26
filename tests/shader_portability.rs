//! Shader portability tests targeting WebGL2 / OpenGL ES 3.00 (including ARM Mali).
//!
//! Compiles every shader in `src/shader/` through `wesl` -> `naga` WGSL -> `naga` GLSL ES 3.00
//! (`is_webgl: true`) and checks that the emitted GLSL ES does not contain constructs rejected
//! by ARM Mali's GLSL ES 3.00 compiler (e.g. `S0032: no default precision defined for variable
//! 'float[6]'` from array-returning functions or local `float[N]` array temporaries).

use naga::back::glsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use wesl::resolver::VirtualResolver;
use wesl::{CompileOptions, Compiler};

/// Minimal WGSL stubs for the Bevy shader modules imported by `src/shader/*.wesl`.
fn make_bevy_resolver(shader_name: &str, source: &str) -> VirtualResolver<'static> {
    let mut resolver = VirtualResolver::new();
    resolver.add_module(
        format!("package::{shader_name}").parse().unwrap(),
        source.to_owned().into(),
    );

    resolver.add_module(
        "bevy_render::view".parse().unwrap(),
        r"
struct View {
    clip_from_world: mat4x4<f32>,
    world_position: vec3<f32>,
    exposure: f32,
    clip_from_view: mat4x4<f32>,
};
"
        .into(),
    );

    resolver.add_module(
        "bevy_render::color_operations".parse().unwrap(),
        r"
fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> { return c; }
fn linear_rgb_to_oklab(c: vec3<f32>) -> vec3<f32> { return c; }
"
        .into(),
    );

    resolver.add_module(
        "bevy_core_pipeline::tonemapping".parse().unwrap(),
        r"
fn tone_mapping(c: vec4<f32>, grading: vec4<f32>) -> vec4<f32> { return c; }
"
        .into(),
    );

    resolver.add_module(
        "bevy_sprite_render::mesh2d::vertex_output".parse().unwrap(),
        r"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
};
"
        .into(),
    );

    resolver.add_module(
        "bevy_sprite_render::mesh2d::view_bindings".parse().unwrap(),
        r"
struct View2d {
    clip_from_world: mat4x4<f32>,
    world_position: vec3<f32>,
    viewport: vec4<f32>,
    color_grading: vec4<f32>,
};
struct Globals2d {
    time: f32,
};
@group(0) @binding(0) var<uniform> view: View2d;
@group(0) @binding(1) var<uniform> globals: Globals2d;
"
        .into(),
    );

    resolver.add_module(
        "bevy_sprite_render::mesh2d::functions".parse().unwrap(),
        r"
fn get_world_from_local(instance_index: u32) -> mat4x4<f32> {
    return mat4x4<f32>(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 1.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 1.0),
    );
}
fn mesh2d_position_local_to_world(world_from_local: mat4x4<f32>, vertex_position: vec4<f32>) -> vec4<f32> {
    return world_from_local * vertex_position;
}
fn mesh2d_position_local_to_clip(world_from_local: mat4x4<f32>, vertex_position: vec4<f32>) -> vec4<f32> {
    return world_from_local * vertex_position;
}
"
        .into(),
    );

    resolver.add_module(
        "bevy_pbr::render::mesh_functions".parse().unwrap(),
        r"
fn get_world_from_local(instance_index: u32) -> mat4x4<f32> {
    return mat4x4<f32>(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 1.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 1.0),
    );
}
"
        .into(),
    );

    resolver.add_module(
        "bevy_pbr::render::mesh_view_bindings".parse().unwrap(),
        r"
struct View3d {
    clip_from_world: mat4x4<f32>,
    world_position: vec3<f32>,
    clip_from_view: mat4x4<f32>,
};
struct Globals3d {
    time: f32,
};
@group(0) @binding(0) var<uniform> view: View3d;
@group(0) @binding(1) var<uniform> globals: Globals3d;
"
        .into(),
    );

    resolver.add_module(
        "bevy_pbr::render::forward_io".parse().unwrap(),
        r"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) @interpolate(flat) instance_index: u32,
};
struct FragmentOutput {
    @location(0) color: vec4<f32>,
};
"
        .into(),
    );

    resolver.add_module(
        "bevy_pbr::render::pbr_types".parse().unwrap(),
        r"
const STANDARD_MATERIAL_FLAGS_UNLIT_BIT: u32 = 32u;
struct StandardMaterial {
    base_color: vec4<f32>,
    emissive: vec4<f32>,
    perceptual_roughness: f32,
    metallic: f32,
    reflectance: vec3<f32>,
    alpha_cutoff: f32,
    flags: u32,
};
struct PbrInput {
    material: StandardMaterial,
    world_position: vec4<f32>,
    world_normal: vec3<f32>,
    N: vec3<f32>,
    V: vec3<f32>,
    frag_coord: vec4<f32>,
    is_orthographic: bool,
    flags: u32,
};
fn pbr_input_new() -> PbrInput {
    var out: PbrInput;
    out.material.base_color = vec4<f32>(1.0);
    out.material.emissive = vec4<f32>(0.0);
    out.material.perceptual_roughness = 0.5;
    out.material.metallic = 0.0;
    out.material.reflectance = vec3<f32>(0.5);
    out.material.alpha_cutoff = 0.5;
    out.material.flags = 0u;
    out.world_position = vec4<f32>(0.0);
    out.world_normal = vec3<f32>(0.0, 1.0, 0.0);
    out.N = vec3<f32>(0.0, 1.0, 0.0);
    out.V = vec3<f32>(0.0, 0.0, 1.0);
    out.frag_coord = vec4<f32>(0.0);
    out.is_orthographic = false;
    out.flags = 0u;
    return out;
}
"
        .into(),
    );

    resolver.add_module(
        "bevy_pbr::render::pbr_fragment".parse().unwrap(),
        r"
import bevy_pbr::render::forward_io::VertexOutput;
import bevy_pbr::render::pbr_types::{PbrInput, pbr_input_new};

fn pbr_input_from_standard_material(in: VertexOutput, is_front: bool) -> PbrInput {
    var pbr = pbr_input_new();
    pbr.world_position = in.world_position;
    pbr.world_normal = in.world_normal;
    pbr.N = in.world_normal;
    pbr.frag_coord = in.position;
    if (!is_front) {
        pbr.N = -pbr.N;
    }
    return pbr;
}
"
        .into(),
    );

    resolver.add_module(
        "bevy_pbr::render::pbr_functions".parse().unwrap(),
        r"
import bevy_pbr::render::pbr_types::{PbrInput, StandardMaterial};

fn alpha_discard(flags: u32, alpha_cutoff: f32, output_color: vec4<f32>) -> vec4<f32> {
    return output_color;
}
fn calculate_view(world_position: vec4<f32>, is_orthographic: bool) -> vec3<f32> {
    return normalize(vec3<f32>(0.0, 0.0, 1.0) - world_position.xyz);
}
fn apply_pbr_lighting(pbr_input: PbrInput) -> vec4<f32> {
    return pbr_input.material.base_color + pbr_input.material.emissive;
}
fn main_pass_post_lighting_processing(pbr_input: PbrInput, output_color: vec4<f32>) -> vec4<f32> {
    return output_color;
}
"
        .into(),
    );

    resolver.add_module(
        "bevy_pbr::render::view_transformations".parse().unwrap(),
        r"
fn position_world_to_clip(world_pos: vec3<f32>) -> vec4<f32> {
    return vec4<f32>(world_pos, 1.0);
}
"
        .into(),
    );

    resolver
}

fn compile_wesl_to_wgsl(path: &str, features: &[&str]) -> String {
    let source = fs::read_to_string(path).unwrap_or_else(|e| panic!("failed to read {path}: {e}"));
    let stem = Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .expect("shader file stem");
    let resolver = make_bevy_resolver(stem, &source);
    let mut options = CompileOptions {
        visibility: false,
        lower: true,
        validate: false,
        ..Default::default()
    };
    let mut feature_map = HashMap::new();
    for f in [
        "PREPASS_PIPELINE",
        "VERTEX_COLORS",
        "VERTEX_UVS_A",
        "TONEMAP_IN_SHADER",
        "SRGB_OUTPUT",
        "OKLAB_OUTPUT",
    ] {
        feature_map.insert(f.to_string(), features.contains(&f).into());
    }
    options.features.flags = feature_map;
    let compiler = Compiler::new_with_resolver(options, resolver);
    compiler
        .compile(stem)
        .unwrap_or_else(|e| panic!("WESL compile failed for {path}: {e}"))
        .to_string()
}

fn compile_wgsl_to_glsl_es300(path: &str, wgsl: &str) -> Vec<(String, String)> {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|e| panic!("naga WGSL parse failed for {path}:\n{}", e.emit_to_string(wgsl)));
    let info = Validator::new(ValidationFlags::all(), Capabilities::default())
        .validate(&module)
        .unwrap_or_else(|e| panic!("naga validation failed for {path}: {e:?}"));

    let mut outputs = Vec::new();
    for ep in &module.entry_points {
        let mut glsl_src = String::new();
        let options = glsl::Options {
            version: glsl::Version::Embedded {
                version: 300,
                is_webgl: true,
            },
            writer_flags: glsl::WriterFlags::ADJUST_COORDINATE_SPACE,
            ..Default::default()
        };
        let pipeline_options = glsl::PipelineOptions {
            shader_stage: ep.stage,
            entry_point: ep.name.clone(),
            multiview: None,
        };
        let mut writer = glsl::Writer::new(
            &mut glsl_src,
            &module,
            &info,
            &options,
            &pipeline_options,
            naga::proc::BoundsCheckPolicies::default(),
        )
        .unwrap_or_else(|e| panic!("GLSL writer init failed for {path}::{}: {e}", ep.name));
        writer
            .write()
            .unwrap_or_else(|e| panic!("GLSL ES 3.00 write failed for {path}::{}: {e}", ep.name));
        outputs.push((ep.name.clone(), glsl_src));
    }
    assert!(
        !outputs.is_empty(),
        "{path} produced no shader entry points"
    );
    outputs
}

/// Rejects GLSL ES 3.00 patterns known to fail on ARM Mali with `S0032`:
/// - array-returning functions (`float[N] fn_name(...)`, `vec4[N] fn_name(...)`, etc.)
/// - local `float[N]` array temporaries inside functions (non-const `float name[N]`)
fn assert_mali_glsl_es_portable(path: &str, entry_point: &str, glsl_src: &str) {
    let mut violations = Vec::new();
    for (line_idx, raw_line) in glsl_src.lines().enumerate() {
        let line = raw_line.trim();
        // 1. Array-returning function declaration/definition, e.g. `float[6] km_lift(...)`
        for ty in ["float[", "int[", "uint[", "vec2[", "vec3[", "vec4["] {
            if line.starts_with(ty) && line.contains('(') && !line.starts_with("const ") {
                violations.push(format!(
                    "line {}: array-returning function: `{line}`",
                    line_idx + 1
                ));
            }
        }
        // 2. Non-const local `float foo[N]` declaration (triggers Mali S0032)
        if let Some(rest) = line.strip_prefix("float ")
            && !line.starts_with("const ")
        {
            let lhs = rest.split('=').next().unwrap_or(rest);
            if lhs.contains('[') && lhs.contains(']') {
                violations.push(format!(
                    "line {}: non-const float[] local variable: `{line}`",
                    line_idx + 1
                ));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "{path} (entry `{entry_point}`) emitted ARM Mali-incompatible GLSL ES 3.00:\n{}",
        violations.join("\n")
    );
}

#[test]
fn all_embedded_shaders_compile_to_mali_safe_glsl_es300() {
    let cases: &[(&str, &[&str])] = &[
        ("src/shader/gradmesh.wesl", &["VERTEX_COLORS", "VERTEX_UVS_A"]),
        ("src/shader/gradmesh2d.wesl", &["VERTEX_COLORS"]),
        ("src/shader/sdf2d.wesl", &[]),
        ("src/shader/instanced.wesl", &["VERTEX_UVS_A"]),
        ("src/shader/standalone.wesl", &[]),
    ];

    for &(path, features) in cases {
        let wgsl = compile_wesl_to_wgsl(path, features);
        let glsl_entries = compile_wgsl_to_glsl_es300(path, &wgsl);
        for (ep_name, glsl_src) in glsl_entries {
            assert_mali_glsl_es_portable(path, &ep_name, &glsl_src);
        }
    }
}

#[test]
#[should_panic(expected = "array-returning function")]
fn mali_guard_rejects_array_returning_function() {
    assert_mali_glsl_es_portable(
        "synthetic.wesl",
        "fragment",
        "float[6] km_lift(vec3 c) {\n    return float[6](0.0,0.0,0.0,0.0,0.0,0.0);\n}\n",
    );
}
