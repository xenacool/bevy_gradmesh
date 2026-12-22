use super::*;
use bevy::math::{Vec2, Vec3};
use bevy::render::mesh::{Mesh, PrimitiveTopology};
use bevy_asset::RenderAssetUsages;
use std::f32::consts::PI;

// --- 2D Mesh builders ---

pub(super) fn build_rectangle(size: Vec2, _detail: ShapeDetail) -> Mesh {
    let (hx, hy) = (size.x / 2.0, size.y / 2.0);
    let vertices = vec![
        Vec3::new(-hx, -hy, 0.0),
        Vec3::new(hx, -hy, 0.0),
        Vec3::new(hx, hy, 0.0),
        Vec3::new(-hx, hy, 0.0),
    ];
    let normals = vec![Vec3::Z; 4];
    let uvs = vec![
        Vec2::new(0.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(0.0, 1.0),
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    build_mesh(vertices, normals, uvs, indices)
}

pub(super) fn build_rectangle_rim(size: Vec2, rim_width: f32, _detail: ShapeDetail) -> Mesh {
    let (hx, hy) = (size.x / 2.0, size.y / 2.0);
    let (ix, iy) = (hx - rim_width, hy - rim_width);
    if ix <= 0.0 || iy <= 0.0 {
        return build_rectangle(size, _detail);
    }
    // Outer ring (CCW) + inner ring (CW) for a hollow rectangle
    let vertices = vec![
        // Outer ring
        Vec3::new(-hx, -hy, 0.0),
        Vec3::new(hx, -hy, 0.0),
        Vec3::new(hx, hy, 0.0),
        Vec3::new(-hx, hy, 0.0),
        // Inner ring
        Vec3::new(-ix, -iy, 0.0),
        Vec3::new(-ix, iy, 0.0),
        Vec3::new(ix, iy, 0.0),
        Vec3::new(ix, -iy, 0.0),
    ];
    let normals = vec![Vec3::Z; 8];
    let uvs = vec![
        Vec2::new(0.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(0.0, 1.0),
        Vec2::new(0.2, 0.2),
        Vec2::new(0.2, 0.8),
        Vec2::new(0.8, 0.8),
        Vec2::new(0.8, 0.2),
    ];
    // Connect outer to inner rings
    let indices = vec![
        // Top edge
        0, 3, 5, 0, 5, 4, // Right edge
        1, 2, 6, 1, 6, 7, // Bottom edge
        2, 3, 5, 2, 5, 6, // Left edge
        0, 4, 7, 0, 7, 1,
    ];
    build_mesh(vertices, normals, uvs, indices)
}

pub(super) fn build_disc(radius: f32, detail: ShapeDetail) -> Mesh {
    let segments = detail.segments() as usize;
    let mut vertices = vec![Vec3::ZERO]; // center vertex
    let mut normals = vec![Vec3::Z];
    let mut uvs = vec![Vec2::new(0.5, 0.5)];
    let mut indices: Vec<u32> = Vec::new();

    for i in 0..=segments {
        let angle = i as f32 * 2.0 * PI / segments as f32;
        vertices.push(Vec3::new(angle.cos() * radius, angle.sin() * radius, 0.0));
        normals.push(Vec3::Z);
        uvs.push(Vec2::new(0.5 + angle.cos() * 0.5, 0.5 + angle.sin() * 0.5));
    }

    for i in 0..segments {
        indices.extend_from_slice(&[0, 1 + i as u32, 2 + i as u32]);
    }

    build_mesh(vertices, normals, uvs, indices)
}

pub(super) fn build_disc_rim(radius: f32, rim_width: f32, detail: ShapeDetail) -> Mesh {
    let segments = detail.segments() as usize;
    let inner_radius = (radius - rim_width).max(0.0);
    if inner_radius <= 0.0 {
        return build_disc(radius, detail);
    }

    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    // Outer ring
    for i in 0..=segments {
        let angle = i as f32 * 2.0 * PI / segments as f32;
        vertices.push(Vec3::new(angle.cos() * radius, angle.sin() * radius, 0.0));
        normals.push(Vec3::Z);
        uvs.push(Vec2::new(0.5 + angle.cos() * 0.5, 0.5 + angle.sin() * 0.5));
    }
    // Inner ring
    for i in 0..=segments {
        let angle = i as f32 * 2.0 * PI / segments as f32;
        vertices.push(Vec3::new(
            angle.cos() * inner_radius,
            angle.sin() * inner_radius,
            0.0,
        ));
        normals.push(Vec3::Z);
        uvs.push(Vec2::new(0.5 + angle.cos() * 0.2, 0.5 + angle.sin() * 0.2));
    }

    let outer = segments as u32 + 1;
    for i in 0..segments {
        let a = i as u32;
        let b = i as u32 + 1;
        let c = outer + i as u32;
        let d = outer + i as u32 + 1;
        indices.extend_from_slice(&[a, b, c, b, d, c]);
    }

    build_mesh(vertices, normals, uvs, indices)
}

pub(super) fn build_polygon(sides: u32, radius: f32, _detail: ShapeDetail) -> Mesh {
    let sides = sides.max(3);
    let mut vertices = vec![Vec3::ZERO]; // center
    let mut normals = vec![Vec3::Z];
    let mut uvs = vec![Vec2::new(0.5, 0.5)];
    let mut indices: Vec<u32> = Vec::new();

    for i in 0..=sides {
        let angle = i as f32 * 2.0 * PI / sides as f32;
        vertices.push(Vec3::new(angle.cos() * radius, angle.sin() * radius, 0.0));
        normals.push(Vec3::Z);
        uvs.push(Vec2::new(0.5 + angle.cos() * 0.5, 0.5 + angle.sin() * 0.5));
    }

    for i in 0..sides {
        indices.extend_from_slice(&[0, 1 + i, 2 + i]);
    }

    build_mesh(vertices, normals, uvs, indices)
}

pub(super) fn build_polygon_rim(sides: u32, radius: f32, rim_width: f32, _detail: ShapeDetail) -> Mesh {
    let sides = sides.max(3);
    let inner_radius = (radius - rim_width).max(0.0);
    if inner_radius <= 0.0 {
        return build_polygon(sides, radius, _detail);
    }

    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    // Outer ring
    for i in 0..=sides {
        let angle = i as f32 * 2.0 * PI / sides as f32;
        vertices.push(Vec3::new(angle.cos() * radius, angle.sin() * radius, 0.0));
        normals.push(Vec3::Z);
        uvs.push(Vec2::new(0.5 + angle.cos() * 0.5, 0.5 + angle.sin() * 0.5));
    }
    // Inner ring
    for i in 0..=sides {
        let angle = i as f32 * 2.0 * PI / sides as f32;
        vertices.push(Vec3::new(
            angle.cos() * inner_radius,
            angle.sin() * inner_radius,
            0.0,
        ));
        normals.push(Vec3::Z);
        uvs.push(Vec2::new(0.5 + angle.cos() * 0.2, 0.5 + angle.sin() * 0.2));
    }

    let outer = (sides + 1) as u32;
    for i in 0..sides {
        let a = i as u32;
        let b = i as u32 + 1;
        let c = outer + i as u32;
        let d = outer + i as u32 + 1;
        indices.extend_from_slice(&[a, b, c, b, d, c]);
    }

    build_mesh(vertices, normals, uvs, indices)
}

pub(super) fn build_ellipse(radius: Vec2, detail: ShapeDetail) -> Mesh {
    let segments = detail.segments() as usize;
    let mut vertices = vec![Vec3::ZERO]; // center
    let mut normals = vec![Vec3::Z];
    let mut uvs = vec![Vec2::new(0.5, 0.5)];
    let mut indices: Vec<u32> = Vec::new();

    for i in 0..=segments {
        let angle = i as f32 * 2.0 * PI / segments as f32;
        vertices.push(Vec3::new(
            angle.cos() * radius.x,
            angle.sin() * radius.y,
            0.0,
        ));
        normals.push(Vec3::Z);
        uvs.push(Vec2::new(0.5 + angle.cos() * 0.5, 0.5 + angle.sin() * 0.5));
    }

    for i in 0..segments {
        indices.extend_from_slice(&[0, 1 + i as u32, 2 + i as u32]);
    }

    build_mesh(vertices, normals, uvs, indices)
}

pub(super) fn build_ellipse_rim(radius: Vec2, rim_width: f32, detail: ShapeDetail) -> Mesh {
    let segments = detail.segments() as usize;
    let inner_x = (radius.x - rim_width).max(0.0);
    let inner_y = (radius.y - rim_width).max(0.0);
    if inner_x <= 0.0 || inner_y <= 0.0 {
        return build_ellipse(radius, detail);
    }

    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    // Outer ring
    for i in 0..=segments {
        let angle = i as f32 * 2.0 * PI / segments as f32;
        vertices.push(Vec3::new(
            angle.cos() * radius.x,
            angle.sin() * radius.y,
            0.0,
        ));
        normals.push(Vec3::Z);
        uvs.push(Vec2::new(0.5 + angle.cos() * 0.5, 0.5 + angle.sin() * 0.5));
    }
    // Inner ring
    for i in 0..=segments {
        let angle = i as f32 * 2.0 * PI / segments as f32;
        vertices.push(Vec3::new(angle.cos() * inner_x, angle.sin() * inner_y, 0.0));
        normals.push(Vec3::Z);
        uvs.push(Vec2::new(0.5 + angle.cos() * 0.2, 0.5 + angle.sin() * 0.2));
    }

    let outer = segments as u32 + 1;
    for i in 0..segments {
        let a = i as u32;
        let b = i as u32 + 1;
        let c = outer + i as u32;
        let d = outer + i as u32 + 1;
        indices.extend_from_slice(&[a, b, c, b, d, c]);
    }

    build_mesh(vertices, normals, uvs, indices)
}

pub(super) fn build_mesh(vertices: Vec<Vec3>, normals: Vec<Vec3>, uvs: Vec<Vec2>, indices: Vec<u32>) -> Mesh {
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, vertices);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(bevy::render::mesh::Indices::U32(indices));
    // Note: we do NOT call compute_normals() here because each primitive builder
    // already computes correct analytical normals. Recomputing would smooth across
    // hard edges (e.g., cube corners, pyramid faces) and cause shading artifacts.
    mesh
}

/// Build a 3D polyline mesh as tube geometry.
/// Delegates to `PolylineConfig::build_gpu_mesh()` from `polyline_gpu.rs`.
pub(super) fn build_polyline3d(config: crate::polyline_gpu::PolylineConfig) -> Mesh {
    config.build_gpu_mesh()
}

/// Build a Bézier curve mesh as a tube along the curve path.
/// Tessellates the curve into points, then builds cylinder segments between them.
pub(super) fn build_bezier_curve(control_points: Vec<Vec3>, thickness: f32, segments: u32) -> Mesh {
    if control_points.len() < 2 {
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, Vec::<Vec3>::new());
        return mesh;
    }

    // Tessellate the Bézier curve into a series of points
    let tessellated = tessellate_bezier(&control_points, 48);

    if tessellated.len() < 2 {
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, Vec::<Vec3>::new());
        return mesh;
    }

    // Share the polyline tube builder: continuous rings, smooth frames, round caps.
    build_polyline3d(crate::polyline_gpu::PolylineConfig {
        points: tessellated,
        thickness,
        radii: None,
        closed: false,
        segments,
    })
}

/// Build a Catmull-Rom spline mesh as a tube along the curve path.
/// Uses the spline module to bake the curve, then sweeps a circular profile.
pub(super) fn build_catmull_rom_3d(config: crate::polyline_gpu::PolylineConfig) -> Mesh {
    use crate::spline::CatmullRomSpline;
    let crate::polyline_gpu::PolylineConfig {
        points,
        thickness,
        closed,
        segments,
        ..
    } = config;
    
    // Need at least 3 points for closed, 2 for open
    let spline = if closed {
        CatmullRomSpline::closed(points).ok()
    } else {
        CatmullRomSpline::open(points).ok()
    };
    
    let Some(spline) = spline else {
        bevy::log::warn!("catmull_rom_3d requires at least 2 points (3 for closed), got fewer");
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, Vec::<Vec3>::new());
        return mesh;
    };
    
    // Bake the spline with a step size that gives smooth results
    let baked = spline.bake(0.1);
    let frames = baked.sweep_frames(None, None);
    
    if frames.len() < 2 {
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, Vec::<Vec3>::new());
        return mesh;
    }
    
    // Build a circular profile for the tube
    let profile_segs = segments.max(4);
    let mut profile = Vec::with_capacity(profile_segs as usize);
    for i in 0..profile_segs {
        let angle = i as f32 * std::f32::consts::TAU / profile_segs as f32;
        profile.push(Vec2::new(angle.cos() * thickness, angle.sin() * thickness));
    }
    
    let options = SweepOptions::default()
        .with_closed(closed)
        .with_caps(!closed);
    
    geometry::sweep_mesh(&profile, &frames.iter().map(|f| f.position).collect::<Vec<_>>(), Some(&frames), &options)
}

/// Tessellate a Bézier curve into a series of points.
/// Supports any number of control points (degree = points - 1) using De Casteljau's algorithm,
/// so every control point influences the curve.
pub(super) fn tessellate_bezier(control_points: &[Vec3], num_segments: u32) -> Vec<Vec3> {
    if control_points.len() < 2 {
        return Vec::new();
    }
    let n = num_segments.max(1);
    let mut scratch = vec![Vec3::ZERO; control_points.len()];
    (0..=n)
        .map(|i| {
            let t = i as f32 / n as f32;
            scratch.copy_from_slice(control_points);
            for level in (1..scratch.len()).rev() {
                for k in 0..level {
                    scratch[k] = scratch[k].lerp(scratch[k + 1], t);
                }
            }
            scratch[0]
        })
        .collect()
}

/// Build an N-pointed star as a 2D flat quad.
pub(super) fn build_star(points: u32, outer_radius: f32, inner_radius: f32, _detail: ShapeDetail) -> Mesh {
    let n = points.max(2) as usize;
    let mut vertices = vec![Vec3::ZERO]; // center vertex
    let mut normals = vec![Vec3::new(0.0, 0.0, 1.0)];
    let mut uvs = vec![Vec2::new(0.5, 0.5)]; // center UV

    // Build outer ring of vertices: for each point, an outer vertex and an inner vertex
    let mut outer_verts = Vec::new();
    for i in 0..n {
        let angle_outer = i as f32 * 2.0 * PI / n as f32 - PI / 2.0; // start from top
        let angle_inner = (i as f32 + 0.5) * 2.0 * PI / n as f32 - PI / 2.0;

        let ox = angle_outer.cos() * outer_radius;
        let oy = angle_outer.sin() * outer_radius;
        outer_verts.push(Vec2::new(ox, oy));

        let ix = angle_inner.cos() * inner_radius;
        let iy = angle_inner.sin() * inner_radius;
        outer_verts.push(Vec2::new(ix, iy));
    }

    let center_idx = 0u32;
    let mut indices = Vec::new();

    // Add outer vertices and triangulate from center
    for (i, v) in outer_verts.iter().enumerate() {
        let idx = (i + 1) as u32;
        vertices.push(Vec3::new(v.x, v.y, 0.0));
        normals.push(Vec3::new(0.0, 0.0, 1.0));
        uvs.push(Vec2::new(
            v.x / outer_radius * 0.5 + 0.5,
            v.y / outer_radius * 0.5 + 0.5,
        ));
        // Each triangle: center, outer, inner (or center, inner, next outer)
        if i + 1 < outer_verts.len() {
            indices.extend_from_slice(&[center_idx, idx, idx + 1]);
        }
    }
    // Close the last triangle
    if !outer_verts.is_empty() {
        indices.extend_from_slice(&[center_idx, outer_verts.len() as u32, 1]);
    }

    build_mesh(vertices, normals, uvs, indices)
}

/// Build a ring/annulus as a 2D flat quad with a hole.
pub(super) fn build_ring(outer_radius: f32, inner_radius: f32, detail: ShapeDetail) -> Mesh {
    if inner_radius >= outer_radius || outer_radius <= 0.0 {
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, Vec::<Vec3>::new());
        return mesh;
    }
    let segments = detail.segments() as usize;
    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();

    // Generate outer and inner ring vertices
    for i in 0..=segments {
        let angle = i as f32 * 2.0 * PI / segments as f32;
        let cos_a = angle.cos();
        let sin_a = angle.sin();

        // Outer vertex
        vertices.push(Vec3::new(cos_a * outer_radius, sin_a * outer_radius, 0.0));
        normals.push(Vec3::new(0.0, 0.0, 1.0));
        uvs.push(Vec2::new(cos_a * 0.5 + 0.5, sin_a * 0.5 + 0.5));

        // Inner vertex
        vertices.push(Vec3::new(cos_a * inner_radius, sin_a * inner_radius, 0.0));
        normals.push(Vec3::new(0.0, 0.0, 1.0));
        uvs.push(Vec2::new(
            cos_a * (inner_radius / outer_radius) * 0.5 + 0.5,
            sin_a * (inner_radius / outer_radius) * 0.5 + 0.5,
        ));
    }

    // Generate quad indices between outer and inner rings
    for i in 0..segments {
        let o1 = (i * 2) as u32;
        let o2 = ((i + 1) * 2) as u32;
        let i1 = (i * 2 + 1) as u32;
        let i2 = ((i + 1) * 2 + 1) as u32;
        // Two triangles per quad
        indices.extend_from_slice(&[o1, o2, i1]);
        indices.extend_from_slice(&[i1, o2, i2]);
    }

    build_mesh(vertices, normals, uvs, indices)
}

/// Build a wedge/pie-slice as a 2D flat quad.
pub(super) fn build_wedge(radius: f32, angle: f32, detail: ShapeDetail) -> Mesh {
    if angle <= 0.0 || radius <= 0.0 {
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, Vec::<Vec3>::new());
        return mesh;
    }
    let segments = if angle >= 2.0 * PI - 0.001 {
        // Full circle case: use disc-like triangulation
        detail.segments() as usize
    } else {
        (detail.segments() as f32 * angle / (2.0 * PI)).ceil() as usize
    };
    let segments = segments.max(2);
    let mut vertices = vec![Vec3::ZERO]; // center
    let mut normals = vec![Vec3::new(0.0, 0.0, 1.0)];
    let mut uvs = vec![Vec2::new(0.5, 0.5)];
    let mut indices = Vec::new();

    for i in 0..=segments {
        let t = i as f32 / segments as f32;
        let a = t * angle;
        let x = a.cos() * radius;
        let y = a.sin() * radius;
        let idx = (i + 1) as u32;
        vertices.push(Vec3::new(x, y, 0.0));
        normals.push(Vec3::new(0.0, 0.0, 1.0));
        uvs.push(Vec2::new(
            t * 0.5 + 0.5 * (a.cos() * 0.5 + 0.5),
            t * 0.5 + 0.5 * (a.sin() * 0.5 + 0.5),
        ));
        if i < segments {
            indices.extend_from_slice(&[0, idx, idx + 1]);
        }
    }

    build_mesh(vertices, normals, uvs, indices)
}

/// Build a tapered cylinder (cone-frustum with flat top and bottom).
pub(super) fn build_tapered_cylinder(
    top_radius: f32,
    bottom_radius: f32,
    height: f32,
    detail: ShapeDetail,
) -> Mesh {
    let segments = detail.segments() as usize;
    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();

    let half_h = height / 2.0;

    // Generate side vertices (bottom and top rings)
    let slope_ny = bottom_radius - top_radius;
    for i in 0..=segments {
        let angle = i as f32 * 2.0 * PI / segments as f32;
        let cos_a = angle.cos();
        let sin_a = angle.sin();
        let u = i as f32 / segments as f32;
        let side_normal = Vec3::new(cos_a * height, slope_ny, sin_a * height)
            .normalize_or(Vec3::new(cos_a, 0.0, sin_a));

        // Bottom ring
        vertices.push(Vec3::new(
            cos_a * bottom_radius,
            -half_h,
            sin_a * bottom_radius,
        ));
        normals.push(side_normal);
        uvs.push(Vec2::new(u, 0.0));

        // Top ring
        vertices.push(Vec3::new(cos_a * top_radius, half_h, sin_a * top_radius));
        normals.push(side_normal);
        uvs.push(Vec2::new(u, 1.0));
    }

    // Side faces: quads between bottom and top rings
    for i in 0..segments {
        let b1 = (i * 2) as u32;
        let b2 = ((i + 1) * 2) as u32;
        let t1 = (i * 2 + 1) as u32;
        let t2 = ((i + 1) * 2 + 1) as u32;
        if bottom_radius > 0.0 {
            indices.extend_from_slice(&[b1, t1, b2]);
        }
        if top_radius > 0.0 {
            indices.extend_from_slice(&[b2, t1, t2]);
        }
    }

    // Bottom cap (dedicated vertices pointing down)
    if bottom_radius > 0.0 {
        let bottom_center_idx = vertices.len() as u32;
        vertices.push(Vec3::new(0.0, -half_h, 0.0));
        normals.push(Vec3::new(0.0, -1.0, 0.0));
        uvs.push(Vec2::new(0.5, 0.5));
        for i in 0..=segments {
            let angle = i as f32 * 2.0 * PI / segments as f32;
            let (sin_a, cos_a) = angle.sin_cos();
            vertices.push(Vec3::new(cos_a * bottom_radius, -half_h, sin_a * bottom_radius));
            normals.push(Vec3::new(0.0, -1.0, 0.0));
            uvs.push(Vec2::new(0.5 + cos_a * 0.5, 0.5 + sin_a * 0.5));
        }
        for i in 0..segments as u32 {
            indices.extend_from_slice(&[
                bottom_center_idx,
                bottom_center_idx + 1 + i,
                bottom_center_idx + 2 + i,
            ]);
        }
    }

    // Top cap (dedicated vertices pointing up)
    if top_radius > 0.0 {
        let top_center_idx = vertices.len() as u32;
        vertices.push(Vec3::new(0.0, half_h, 0.0));
        normals.push(Vec3::new(0.0, 1.0, 0.0));
        uvs.push(Vec2::new(0.5, 0.5));
        for i in 0..=segments {
            let angle = i as f32 * 2.0 * PI / segments as f32;
            let (sin_a, cos_a) = angle.sin_cos();
            vertices.push(Vec3::new(cos_a * top_radius, half_h, sin_a * top_radius));
            normals.push(Vec3::new(0.0, 1.0, 0.0));
            uvs.push(Vec2::new(0.5 + cos_a * 0.5, 0.5 + sin_a * 0.5));
        }
        for i in 0..segments as u32 {
            indices.extend_from_slice(&[
                top_center_idx,
                top_center_idx + 2 + i,
                top_center_idx + 1 + i,
            ]);
        }
    }

    build_mesh(vertices, normals, uvs, indices)
}

pub(super) fn mesh_bounds(mesh: &Mesh) -> ShapeBounds {
    use bevy::render::mesh::VertexAttributeValues;
    match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
        Some(VertexAttributeValues::Float32x3(p)) => {
            ShapeBounds::from_points(p.iter().map(|p| Vec3::from_array(*p)))
        }
        _ => ShapeBounds::default(),
    }
}

