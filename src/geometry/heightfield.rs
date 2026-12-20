use super::{MeshData, WHITE};
use bevy::math::{Vec2, Vec3};
use bevy::render::mesh::Mesh;

// --- Heightfield ---

/// How far the skirts of a heightfield hang below the edge, as a fraction of
/// the larger extent.
const SKIRT_FRACTION: f32 = 0.1;

/// Depth of the skirts [`heightfield_mesh`] adds around the edge.
pub(crate) fn heightfield_skirt_depth(extent: Vec2) -> f32 {
    extent.x.abs().max(extent.y.abs()) * SKIRT_FRACTION
}

/// Checks the inputs of a heightfield; the error says what is wrong.
pub(crate) fn heightfield_check(
    size: bevy::math::UVec2,
    heights: usize,
    holes: Option<&[bool]>,
    border: Option<&crate::shape::HeightfieldBorder>,
) -> Result<(), String> {
    let (sx, sy) = (size.x as usize, size.y as usize);
    if sx < 2 || sy < 2 || heights != sx * sy {
        return Err(format!(
            "size {}x{} needs at least 2x2 samples and {} heights, got {}",
            size.x,
            size.y,
            sx * sy,
            heights
        ));
    }
    if let Some(h) = holes
        && h.len() != (sx - 1) * (sy - 1)
    {
        return Err(format!(
            "the hole mask needs one flag per cell, {}, got {}",
            (sx - 1) * (sy - 1),
            h.len()
        ));
    }
    if let Some(b) = border
        && (b.west.len() != sy || b.east.len() != sy || b.north.len() != sx || b.south.len() != sx)
    {
        return Err(format!(
            "the border needs {sy} samples on its west and east sides and {sx} on its north and south sides, got {}, {}, {} and {}",
            b.west.len(),
            b.east.len(),
            b.north.len(),
            b.south.len()
        ));
    }
    Ok(())
}

/// Which grid vertices a cell mask leaves in the mesh: those that touch at
/// least one cell that is not a hole.
fn heightfield_used(sx: usize, sy: usize, holes: Option<&[bool]>) -> Vec<bool> {
    let solid = |cx: usize, cy: usize| holes.is_none_or(|h| !h[cx + cy * (sx - 1)]);
    let mut used = vec![false; sx * sy];
    for cy in 0..sy - 1 {
        for cx in 0..sx - 1 {
            if solid(cx, cy) {
                for (x, y) in [(cx, cy), (cx + 1, cy), (cx, cy + 1), (cx + 1, cy + 1)] {
                    used[x + y * sx] = true;
                }
            }
        }
    }
    used
}

/// The four edges of the grid, each walked so a skirt faces outwards: grid
/// vertices in order, and for every step the cell it borders.
fn heightfield_edges(sx: usize, sy: usize) -> [(Vec<(usize, usize)>, Vec<(usize, usize)>); 4] {
    [
        (
            (0..sx).map(|x| (x, 0)).collect(),
            (0..sx - 1).map(|i| (i, 0)).collect(),
        ),
        (
            (0..sx).rev().map(|x| (x, sy - 1)).collect(),
            (0..sx - 1).map(|i| (sx - 2 - i, sy - 2)).collect(),
        ),
        (
            (0..sy).rev().map(|y| (0, y)).collect(),
            (0..sy - 1).map(|i| (0, sy - 2 - i)).collect(),
        ),
        (
            (0..sy).map(|y| (sx - 1, y)).collect(),
            (0..sy - 1).map(|i| (sx - 2, i)).collect(),
        ),
    ]
}

/// Bounds of a heightfield without and with its skirts, as `(surface, full)`.
/// Vertices that only touch holes, and skirts under holes, do not count.
pub(crate) fn heightfield_bounds(
    size: bevy::math::UVec2,
    extent: Vec2,
    heights: &[f32],
    holes: Option<&[bool]>,
) -> (crate::shape::ShapeBounds, crate::shape::ShapeBounds) {
    use crate::shape::ShapeBounds;
    let (sx, sy) = (size.x as usize, size.y as usize);
    let used = heightfield_used(sx, sy, holes);
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for (i, &h) in heights.iter().enumerate() {
        if used[i] {
            lo = lo.min(h);
            hi = hi.max(h);
        }
    }
    if lo > hi {
        return (ShapeBounds::default(), ShapeBounds::default());
    }
    let skirt = heightfield_skirt_depth(extent);
    let mut skirt_lo = lo;
    for (verts, cells) in heightfield_edges(sx, sy) {
        for (i, &(cx, cy)) in cells.iter().enumerate() {
            if holes.is_none_or(|h| !h[cx + cy * (sx - 1)]) {
                for (x, y) in [verts[i], verts[i + 1]] {
                    skirt_lo = skirt_lo.min(heights[x + y * sx] - skirt);
                }
            }
        }
    }
    let make = |lo: f32| ShapeBounds {
        min: Vec3::new(-extent.x * 0.5, lo, -extent.y * 0.5),
        max: Vec3::new(extent.x * 0.5, hi, extent.y * 0.5),
    };
    (make(lo), make(skirt_lo))
}

/// A grid of `size.x * size.y` height samples over `extent`, centred on the
/// origin in XZ (`heights[x + y * size.x]` is the sample at column `x`, row `y`,
/// rows running along +Z).
///
/// Normals come from central differences, UVs run 0 to 1 over the grid, and
/// skirts hang below the edges of the grid so cracks between neighbouring
/// chunks stay hidden. A `holes` cell (`holes[cx + cy * (size.x - 1)]`) has no
/// triangles, and no skirt below it; vertices only holes touch are left out.
/// With a `border`, the normals of the edge vertices use the neighbour heights
/// beyond the edge instead of one-sided differences. Invalid input returns an
/// empty mesh and logs a warning.
/// Resolves optional per-vertex (`sx * sy`) or per-cell (`(sx - 1) * (sy - 1)`)
/// linear RGBA colors to one color per grid vertex, returning `None` if no colors
/// were provided or if the length does not match either layout.
fn resolve_heightfield_vertex_colors(
    sx: usize,
    sy: usize,
    colors: Option<&[[f32; 4]]>,
) -> Option<Vec<[f32; 4]>> {
    let cols = colors?;
    let vertex_count = sx * sy;
    let cw = sx - 1;
    let ch = sy - 1;
    let cell_count = cw * ch;
    if cols.len() == vertex_count {
        Some(cols.to_vec())
    } else if cols.len() == cell_count {
        let mut out = Vec::with_capacity(vertex_count);
        for y in 0..sy {
            for x in 0..sx {
                let mut sum = [0.0_f32; 4];
                let mut count = 0.0_f32;
                for cy in y.saturating_sub(1)..=y.min(ch - 1) {
                    for cx in x.saturating_sub(1)..=x.min(cw - 1) {
                        let c = cols[cx + cy * cw];
                        for k in 0..4 {
                            sum[k] += c[k];
                        }
                        count += 1.0;
                    }
                }
                let inv = if count > 0.0 { 1.0 / count } else { 1.0 };
                out.push([sum[0] * inv, sum[1] * inv, sum[2] * inv, sum[3] * inv]);
            }
        }
        Some(out)
    } else {
        bevy::log::warn!(
            "heightfield colors: expected {} (per-vertex) or {} (per-cell), got {}; ignoring colors",
            vertex_count,
            cell_count,
            cols.len()
        );
        None
    }
}

pub(crate) fn heightfield_mesh(
    size: bevy::math::UVec2,
    extent: Vec2,
    heights: &[f32],
    holes: Option<&[bool]>,
    hole_edge: crate::shape::HoleEdge,
    border: Option<&crate::shape::HeightfieldBorder>,
    colors: Option<&[[f32; 4]]>,
) -> Mesh {
    if let Err(why) = heightfield_check(size, heights.len(), holes, border) {
        bevy::log::warn!("heightfield: {why}; building an empty mesh");
        return MeshData::default().into_mesh(false);
    }
    let (sx, sy) = (size.x as usize, size.y as usize);
    let vertex_colors = resolve_heightfield_vertex_colors(sx, sy, colors);
    let with_colors = vertex_colors.is_some();
    if let Some(holes) = holes
        && hole_edge != crate::shape::HoleEdge::Cells
    {
        return heightfield_mesh_cut(
            size,
            extent,
            heights,
            holes,
            hole_edge,
            border,
            vertex_colors.as_deref(),
            colors,
        );
    }
    let hx = extent.x / (sx - 1) as f32;
    let hz = extent.y / (sy - 1) as f32;
    let at = |x: usize, y: usize| heights[x + y * sx];
    let skirt = heightfield_skirt_depth(extent);
    let used = heightfield_used(sx, sy, holes);

    let mut data = MeshData::default();
    let mut id: Vec<Option<u32>> = vec![None; sx * sy];
    for y in 0..sy {
        for x in 0..sx {
            if !used[x + y * sx] {
                continue;
            }
            let c = at(x, y);
            let left = if x > 0 { Some(at(x - 1, y)) } else { border.map(|b| b.west[y]) };
            let right = if x + 1 < sx { Some(at(x + 1, y)) } else { border.map(|b| b.east[y]) };
            let back = if y > 0 { Some(at(x, y - 1)) } else { border.map(|b| b.north[x]) };
            let front = if y + 1 < sy { Some(at(x, y + 1)) } else { border.map(|b| b.south[x]) };
            let slope = |lo: Option<f32>, hi: Option<f32>, step: f32| match (lo, hi) {
                (Some(l), Some(r)) => (r - l) / (2.0 * step),
                (Some(l), None) => (c - l) / step,
                (None, Some(r)) => (r - c) / step,
                (None, None) => 0.0,
            };
            let normal = Vec3::new(-slope(left, right, hx), 1.0, -slope(back, front, hz)).normalize();
            let pos = Vec3::new(
                (x as f32 / (sx - 1) as f32 - 0.5) * extent.x,
                c,
                (y as f32 / (sy - 1) as f32 - 0.5) * extent.y,
            );
            let uv = Vec2::new(x as f32 / (sx - 1) as f32, y as f32 / (sy - 1) as f32);
            let col = vertex_colors
                .as_ref()
                .map_or(WHITE, |vc| vc[x + y * sx]);
            id[x + y * sx] = Some(data.push(pos, normal, uv, col));
        }
    }
    let v = |x: usize, y: usize| id[x + y * sx].expect("a vertex of a solid cell is used");
    let solid = |cx: usize, cy: usize| holes.is_none_or(|h| !h[cx + cy * (sx - 1)]);
    for y in 0..sy - 1 {
        for x in 0..sx - 1 {
            if !solid(x, y) {
                continue;
            }
            let (a, b, c, d) = (v(x, y), v(x, y + 1), v(x + 1, y), v(x + 1, y + 1));
            data.tri(a, b, c);
            data.tri(c, b, d);
        }
    }

    // Skirts: only under edge cells that are not holes.
    let mut skirt_id: Vec<Option<u32>> = vec![None; sx * sy];
    for (verts, cells) in heightfield_edges(sx, sy) {
        for (i, &(cx, cy)) in cells.iter().enumerate() {
            if !solid(cx, cy) {
                continue;
            }
            let mut ends = [0u32; 2];
            let mut drops = [0u32; 2];
            for k in 0..2 {
                let (x, y) = verts[i + k];
                let e = v(x, y);
                let s = *skirt_id[x + y * sx].get_or_insert_with(|| {
                    let (p, n, uv, col) = (
                        data.positions[e as usize],
                        data.normals[e as usize],
                        data.uvs[e as usize],
                        data.colors[e as usize],
                    );
                    data.push(p - Vec3::Y * skirt, n, uv, col)
                });
                ends[k] = e;
                drops[k] = s;
            }
            data.tri(ends[0], ends[1], drops[0]);
            data.tri(ends[1], drops[1], drops[0]);
        }
    }
    data.into_mesh(with_colors)
}

// --- Heightfield hole outlines ---

/// The coverage a point needs to count as land.
const HOLE_ISO: f32 = 0.5;

/// A cut this close to a vertex is moved onto it, so no sliver triangles remain.
const CUT_SNAP: f32 = 1e-4;

/// A point of the cut heightfield: a source vertex (a grid vertex, or the
/// centre vertex of a cell, which comes after all grid vertices) or the point
/// where the outline crosses the edge between two source vertices (lowest key
/// first, so that both triangles sharing the edge find the same point).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum CutPoint {
    Source(u32),
    Cut(u32, u32),
}

/// Source vertices of a cut heightfield with their land coverage: the outline
/// runs where the coverage crosses [`HOLE_ISO`], linear along every edge.
struct CutGrid {
    pos: Vec<Vec3>,
    nrm: Vec<Vec3>,
    uv: Vec<Vec2>,
    col: Vec<[f32; 4]>,
    cover: Vec<f32>,
}

impl CutGrid {
    fn cut_t(&self, lo: u32, hi: u32) -> f32 {
        let (a, b) = (self.cover[lo as usize], self.cover[hi as usize]);
        (HOLE_ISO - a) / (b - a)
    }

    /// Where the outline crosses the edge between `a` and `b`, which must lie
    /// on different sides of it.
    fn cut(&self, a: u32, b: u32) -> CutPoint {
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        let t = self.cut_t(lo, hi);
        if t <= CUT_SNAP {
            CutPoint::Source(lo)
        } else if t >= 1.0 - CUT_SNAP {
            CutPoint::Source(hi)
        } else {
            CutPoint::Cut(lo, hi)
        }
    }

    fn vertex(&self, p: CutPoint) -> (Vec3, Vec3, Vec2, [f32; 4]) {
        match p {
            CutPoint::Source(k) => (
                self.pos[k as usize],
                self.nrm[k as usize],
                self.uv[k as usize],
                self.col[k as usize],
            ),
            CutPoint::Cut(lo, hi) => {
                let (lo, hi) = (lo as usize, hi as usize);
                let t = self.cut_t(lo as u32, hi as u32);
                let ca = self.col[lo];
                let cb = self.col[hi];
                let col = [
                    ca[0] + (cb[0] - ca[0]) * t,
                    ca[1] + (cb[1] - ca[1]) * t,
                    ca[2] + (cb[2] - ca[2]) * t,
                    ca[3] + (cb[3] - ca[3]) * t,
                ];
                (
                    self.pos[lo].lerp(self.pos[hi], t),
                    self.nrm[lo].lerp(self.nrm[hi], t).normalize_or(Vec3::Y),
                    self.uv[lo].lerp(self.uv[hi], t),
                    col,
                )
            }
        }
    }
}

/// Mesh under construction: vertices are created the first time a point is used.
struct CutMesh {
    data: MeshData,
    ids: std::collections::HashMap<CutPoint, u32>,
    skirt_ids: std::collections::HashMap<CutPoint, u32>,
    skirt: f32,
}

impl CutMesh {
    fn id(&mut self, grid: &CutGrid, p: CutPoint) -> u32 {
        if let Some(&i) = self.ids.get(&p) {
            return i;
        }
        let (pos, nrm, uv, col) = grid.vertex(p);
        let i = self.data.push(pos, nrm, uv, col);
        self.ids.insert(p, i);
        i
    }

    /// A skirt under the chunk edge from `p` to `q`, walked with the land on
    /// the left as seen from above.
    fn skirt(&mut self, grid: &CutGrid, p: CutPoint, q: CutPoint) {
        if p == q {
            return;
        }
        let (pi, qi) = (self.id(grid, p), self.id(grid, q));
        let drop = |mesh: &mut Self, point: CutPoint, top: u32| {
            if let Some(&i) = mesh.skirt_ids.get(&point) {
                return i;
            }
            let i = mesh.data.push(
                mesh.data.positions[top as usize] - Vec3::Y * mesh.skirt,
                mesh.data.normals[top as usize],
                mesh.data.uvs[top as usize],
                mesh.data.colors[top as usize],
            );
            mesh.skirt_ids.insert(point, i);
            i
        };
        let (pd, qd) = (drop(self, p, pi), drop(self, q, qi));
        self.data.tri(qi, pi, qd);
        self.data.tri(pi, pd, qd);
    }
}

/// Land coverage of every cell centre: 1 for land, 0 for a hole. With
/// [`HoleEdge::Smooth`](crate::shape::HoleEdge::Smooth) the mask is blurred over
/// the 3 x 3 cells around, then pushed back to at least 0.75 on land and at most
/// 0.25 on a hole, so that no hole and no island of land can vanish.
fn heightfield_cell_cover(
    sx: usize,
    sy: usize,
    holes: &[bool],
    edge: crate::shape::HoleEdge,
) -> Vec<f32> {
    let (cw, ch) = (sx - 1, sy - 1);
    let land = |x: usize, y: usize| if holes[x + y * cw] { 0.0 } else { 1.0 };
    let mut cover = Vec::with_capacity(cw * ch);
    for y in 0..ch {
        for x in 0..cw {
            let own = land(x, y);
            if edge != crate::shape::HoleEdge::Smooth {
                cover.push(own);
                continue;
            }
            const WEIGHTS: [[f32; 3]; 3] = [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]];
            let mut sum = 0.0;
            for (dy, row) in WEIGHTS.iter().enumerate() {
                for (dx, w) in row.iter().enumerate() {
                    let nx = (x + dx).saturating_sub(1).min(cw - 1);
                    let ny = (y + dy).saturating_sub(1).min(ch - 1);
                    sum += w * land(nx, ny);
                }
            }
            let blurred = sum / 16.0;
            cover.push(if own > 0.5 { blurred.max(0.75) } else { blurred.min(0.25) });
        }
    }
    cover
}

/// [`heightfield_mesh`] with the outline of the holes cut through the cells.
///
/// Every cell that touches the outline gets a centre vertex and is built as
/// four triangles around it, each clipped to the land. Cells that are land from
/// corner to corner keep the two triangles of the plain mesh, so the two meshes
/// agree away from the holes and share their edge vertices.
fn heightfield_mesh_cut(
    size: bevy::math::UVec2,
    extent: Vec2,
    heights: &[f32],
    holes: &[bool],
    edge: crate::shape::HoleEdge,
    border: Option<&crate::shape::HeightfieldBorder>,
    vertex_colors: Option<&[[f32; 4]]>,
    raw_colors: Option<&[[f32; 4]]>,
) -> Mesh {
    let (sx, sy) = (size.x as usize, size.y as usize);
    let (cw, ch) = (sx - 1, sy - 1);
    let hx = extent.x / cw as f32;
    let hz = extent.y / ch as f32;
    let at = |x: usize, y: usize| heights[x + y * sx];
    let used = heightfield_used(sx, sy, Some(holes));
    let cell_cover = heightfield_cell_cover(sx, sy, holes, edge);
    let with_colors = vertex_colors.is_some();

    let mut grid = CutGrid {
        pos: Vec::with_capacity(sx * sy + cw * ch),
        nrm: Vec::with_capacity(sx * sy + cw * ch),
        uv: Vec::with_capacity(sx * sy + cw * ch),
        col: Vec::with_capacity(sx * sy + cw * ch),
        cover: Vec::with_capacity(sx * sy + cw * ch),
    };
    for y in 0..sy {
        for x in 0..sx {
            let c = at(x, y);
            let left = if x > 0 { Some(at(x - 1, y)) } else { border.map(|b| b.west[y]) };
            let right = if x + 1 < sx { Some(at(x + 1, y)) } else { border.map(|b| b.east[y]) };
            let back = if y > 0 { Some(at(x, y - 1)) } else { border.map(|b| b.north[x]) };
            let front = if y + 1 < sy { Some(at(x, y + 1)) } else { border.map(|b| b.south[x]) };
            let slope = |lo: Option<f32>, hi: Option<f32>, step: f32| match (lo, hi) {
                (Some(l), Some(r)) => (r - l) / (2.0 * step),
                (Some(l), None) => (c - l) / step,
                (None, Some(r)) => (r - c) / step,
                (None, None) => 0.0,
            };
            grid.nrm.push(Vec3::new(-slope(left, right, hx), 1.0, -slope(back, front, hz)).normalize());
            grid.pos.push(Vec3::new(
                (x as f32 / cw as f32 - 0.5) * extent.x,
                c,
                (y as f32 / ch as f32 - 0.5) * extent.y,
            ));
            grid.uv.push(Vec2::new(x as f32 / cw as f32, y as f32 / ch as f32));
            grid.col.push(vertex_colors.map_or(WHITE, |vc| vc[x + y * sx]));
            // Coverage of a grid vertex: the mean over the cells around it.
            let (mut sum, mut count) = (0.0, 0.0);
            for cy in y.saturating_sub(1)..=y.min(ch - 1) {
                for cx in x.saturating_sub(1)..=x.min(cw - 1) {
                    sum += cell_cover[cx + cy * cw];
                    count += 1.0;
                }
            }
            grid.cover.push(sum / count);
        }
    }
    let key = |x: usize, y: usize| (x + y * sx) as u32;
    for cy in 0..ch {
        for cx in 0..cw {
            let corners = [key(cx, cy), key(cx, cy + 1), key(cx + 1, cy + 1), key(cx + 1, cy)];
            let on_land: Vec<u32> = corners.iter().copied().filter(|&k| used[k as usize]).collect();
            let from = if on_land.is_empty() { &corners[..] } else { &on_land[..] };
            let height = from.iter().map(|&k| grid.pos[k as usize].y).sum::<f32>() / from.len() as f32;
            let mean = |f: &dyn Fn(u32) -> Vec3| corners.iter().map(|&k| f(k)).sum::<Vec3>() / 4.0;
            let centre = mean(&|k| grid.pos[k as usize]);
            grid.pos.push(Vec3::new(centre.x, height, centre.z));
            grid.nrm.push(mean(&|k| grid.nrm[k as usize]).normalize_or(Vec3::Y));
            let uv = corners.iter().map(|&k| grid.uv[k as usize]).sum::<Vec2>() / 4.0;
            grid.uv.push(uv);
            let center_col = if let Some(raw) = raw_colors.filter(|r| r.len() == cw * ch) {
                raw[cx + cy * cw]
            } else {
                let mut sum = [0.0_f32; 4];
                for &k in &corners {
                    let c = grid.col[k as usize];
                    for ch_i in 0..4 {
                        sum[ch_i] += c[ch_i];
                    }
                }
                [sum[0] * 0.25, sum[1] * 0.25, sum[2] * 0.25, sum[3] * 0.25]
            };
            grid.col.push(center_col);
            grid.cover.push(cell_cover[cx + cy * cw]);
        }
    }

    let mut mesh = CutMesh {
        data: MeshData::default(),
        ids: std::collections::HashMap::new(),
        skirt_ids: std::collections::HashMap::new(),
        skirt: heightfield_skirt_depth(extent),
    };
    for cy in 0..ch {
        for cx in 0..cw {
            let centre = (sx * sy + cx + cy * cw) as u32;
            let corners = [key(cx, cy), key(cx, cy + 1), key(cx + 1, cy + 1), key(cx + 1, cy)];
            // Side `i` of the cell runs from corner `i` to corner `i + 1`.
            let on_chunk_edge = [cx == 0, cy + 1 == sy - 1, cx + 1 == sx - 1, cy == 0];
            let land = |k: u32| grid.cover[k as usize] >= HOLE_ISO;
            if land(centre) && corners.iter().all(|&k| land(k)) {
                let ids = corners.map(|k| mesh.id(&grid, CutPoint::Source(k)));
                mesh.data.tri(ids[0], ids[1], ids[3]);
                mesh.data.tri(ids[3], ids[1], ids[2]);
                for i in 0..4 {
                    if on_chunk_edge[i] {
                        let (p, q) = (corners[i], corners[(i + 1) % 4]);
                        mesh.skirt(&grid, CutPoint::Source(p), CutPoint::Source(q));
                    }
                }
                continue;
            }
            for i in 0..4 {
                let (p, q) = (corners[i], corners[(i + 1) % 4]);
                let triangle = [centre, p, q];
                // Clip the triangle to the land.
                let mut polygon: Vec<CutPoint> = Vec::with_capacity(4);
                for j in 0..3 {
                    let (a, b) = (triangle[j], triangle[(j + 1) % 3]);
                    let (a_in, b_in) = (land(a), land(b));
                    if a_in {
                        polygon.push(CutPoint::Source(a));
                    }
                    if a_in != b_in {
                        polygon.push(grid.cut(a, b));
                    }
                }
                polygon.dedup();
                while polygon.len() > 1 && polygon.first() == polygon.last() {
                    polygon.pop();
                }
                if polygon.len() < 3 {
                    continue;
                }
                let ids: Vec<u32> = polygon.iter().map(|&pt| mesh.id(&grid, pt)).collect();
                for j in 1..ids.len() - 1 {
                    mesh.data.tri(ids[0], ids[j], ids[j + 1]);
                }
                if on_chunk_edge[i] {
                    let on_side = |pt: CutPoint| {
                        pt == CutPoint::Source(p)
                            || pt == CutPoint::Source(q)
                            || pt == CutPoint::Cut(p.min(q), p.max(q))
                    };
                    for j in 0..polygon.len() {
                        let (a, b) = (polygon[j], polygon[(j + 1) % polygon.len()]);
                        if on_side(a) && on_side(b) {
                            mesh.skirt(&grid, a, b);
                        }
                    }
                }
            }
        }
    }
    mesh.data.into_mesh(with_colors)
}

