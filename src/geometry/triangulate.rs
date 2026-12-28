use super::{SMOOTH_COS, WHITE};
use bevy::math::Vec2;

// --- 2D ring helpers ---

pub(crate) fn signed_area(ring: &[Vec2]) -> f32 {
    if ring.len() < 3 {
        return 0.0;
    }
    let n = ring.len();
    let mut sum = 0.0_f64;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        sum += f64::from(a.x) * f64::from(b.y) - f64::from(b.x) * f64::from(a.y);
    }
    #[allow(clippy::cast_possible_truncation)]
    let area = (sum * 0.5) as f32;
    area
}

/// A cleaned polygon ring with optional per-vertex colours.
#[derive(Clone, Debug)]
pub(super) struct Ring {
    pub(super) pts: Vec<Vec2>,
    pub(super) colors: Option<Vec<[f32; 4]>>,
}

impl Ring {
    /// Drops repeated points and the closing duplicate, then winds the ring
    /// counter-clockwise (`ccw`) or clockwise, keeping colours aligned.
    pub(super) fn new(points: &[Vec2], colors: Option<&[[f32; 4]]>, ccw: bool) -> Option<Self> {
        let colors = colors.filter(|c| c.len() == points.len());
        let mut keep: Vec<usize> = Vec::with_capacity(points.len());
        for (i, p) in points.iter().enumerate() {
            if keep.last().is_none_or(|&k| points[k].distance_squared(*p) > 1e-10) {
                keep.push(i);
            }
        }
        while keep.len() > 1 && points[keep[0]].distance_squared(points[keep[keep.len() - 1]]) <= 1e-10
        {
            keep.pop();
        }
        if keep.len() < 3 {
            return None;
        }
        let area: f32 = {
            let pts: Vec<Vec2> = keep.iter().map(|&i| points[i]).collect();
            signed_area(&pts)
        };
        if area.abs() < 1e-12 {
            return None;
        }
        if (area > 0.0) != ccw {
            keep.reverse();
        }
        Some(Self {
            pts: keep.iter().map(|&i| points[i]).collect(),
            colors: colors.map(|c| keep.iter().map(|&i| c[i]).collect()),
        })
    }

    pub(super) fn len(&self) -> usize {
        self.pts.len()
    }

    pub(super) fn color(&self, i: usize) -> [f32; 4] {
        self.colors.as_ref().map_or(WHITE, |c| c[i])
    }

    /// Unit normal of edge `i -> i + 1` pointing away from the material (the
    /// material is on the left of every edge of a counter-clockwise outer ring or
    /// a clockwise hole).
    pub(super) fn edge_normal(&self, i: usize) -> Vec2 {
        let d = self.pts[(i + 1) % self.len()] - self.pts[i];
        Vec2::new(d.y, -d.x).normalize_or_zero()
    }

    /// Outward normal used at vertex `k` for edge `edge`: smoothed with the
    /// neighbouring edge when the corner is gentle, the edge normal otherwise.
    pub(super) fn vertex_normal(&self, k: usize, edge: usize) -> Vec2 {
        let n = self.len();
        let prev = self.edge_normal((k + n - 1) % n);
        let next = self.edge_normal(k);
        if prev.dot(next) > SMOOTH_COS {
            (prev + next).normalize_or(self.edge_normal(edge))
        } else {
            self.edge_normal(edge)
        }
    }

    /// Moves every vertex by `d` towards the material using mitred offsets.
    pub(super) fn inset(&self, d: f32) -> Vec<Vec2> {
        if d == 0.0 {
            return self.pts.clone();
        }
        let n = self.len();
        (0..n)
            .map(|i| {
                let prev = self.pts[(i + n - 1) % n];
                let next = self.pts[(i + 1) % n];
                let e0 = (self.pts[i] - prev).normalize_or_zero();
                let e1 = (next - self.pts[i]).normalize_or_zero();
                let l0 = Vec2::new(-e0.y, e0.x);
                let l1 = Vec2::new(-e1.y, e1.x);
                let bis = l0 + l1;
                let miter = if bis.length_squared() < 1e-8 {
                    l0
                } else {
                    let m = bis / (1.0 + l0.dot(l1)).max(1e-3);
                    if m.length() > 2.0 { m.normalize() * 2.0 } else { m }
                };
                self.pts[i] + miter * d
            })
            .collect()
    }
}

// --- Triangulation with holes ---

fn same(a: Vec2, b: Vec2) -> bool {
    a.distance_squared(b) < 1e-10
}

fn point_on_segment(p: Vec2, a: Vec2, b: Vec2) -> bool {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-12 {
        return same(p, a);
    }
    let ap = p - a;
    if ab.perp_dot(ap).abs() > 1e-6 * len_sq.sqrt() {
        return false;
    }
    let dot = ap.dot(ab);
    dot >= -1e-6 * len_sq && dot <= len_sq * (1.0 + 1e-6)
}

/// Returns true if segment `(a, b)` crosses, overlaps, or grazes an
/// intermediate vertex of bridge `(m, v)`.
fn segments_block(m: Vec2, v: Vec2, a: Vec2, b: Vec2) -> bool {
    let am = same(a, m);
    let av = same(a, v);
    let bm = same(b, m);
    let bv = same(b, v);

    if (am && bv) || (av && bm) {
        return true;
    }
    if am || av || bm || bv {
        // Shared endpoint: blocks if the other endpoint lies on `(m, v)` or if
        // the edge runs collinearly along `(m, v)`.
        let (shared, other) = if am || av { (a, b) } else { (b, a) };
        let dir = if same(shared, m) { v - m } else { m - v };
        let edge = other - shared;
        let d_len = dir.length();
        let e_len = edge.length();
        if d_len > 1e-9 && e_len > 1e-9 {
            if dir.perp_dot(edge).abs() <= 1e-6 * d_len * e_len && dir.dot(edge) > 0.0 {
                return true;
            }
        }
        return false;
    }

    let o = |p: Vec2, q: Vec2, r: Vec2| (q - p).perp_dot(r - p);
    let (o1, o2, o3, o4) = (o(m, v, a), o(m, v, b), o(a, b, m), o(a, b, v));
    if ((o1 > 1e-9 && o2 < -1e-9) || (o1 < -1e-9 && o2 > 1e-9))
        && ((o3 > 1e-9 && o4 < -1e-9) || (o3 < -1e-9 && o4 > 1e-9))
    {
        return true;
    }
    point_on_segment(a, m, v)
        || point_on_segment(b, m, v)
        || point_on_segment(m, a, b)
        || point_on_segment(v, a, b)
}

/// Returns true if the directed segment `curr -> target` enters the local
/// interior of a ring where the material lies to the left of `prev -> curr`
/// and `curr -> next` (true for both CCW outer rings and CW holes).
fn in_cone(prev: Vec2, curr: Vec2, next: Vec2, target: Vec2) -> bool {
    let u = curr - prev;
    let v = next - curr;
    let d = target - curr;
    let u_len = u.length();
    let v_len = v.length();
    let d_len = d.length();
    if u_len <= 1e-9 || v_len <= 1e-9 || d_len <= 1e-9 {
        return false;
    }
    let cross = u.perp_dot(v);
    let eps_uv = 1e-7 * u_len * v_len;
    let eps_ud = 1e-7 * u_len * d_len;
    let eps_vd = 1e-7 * v_len * d_len;
    let left_u = u.perp_dot(d);
    let left_v = v.perp_dot(d);
    if cross > eps_uv {
        // Convex corner: interior is strictly left of both incident edges.
        left_u > eps_ud && left_v > eps_vd
    } else if cross < -eps_uv {
        // Reflex corner: interior is strictly left of either incident edge.
        left_u > eps_ud || left_v > eps_vd
    } else if u.dot(v) > 0.0 {
        // Straight 180-degree collinear vertex: interior is left of u.
        left_u > eps_ud
    } else {
        // 360-degree fold-back spike (prev == next): everything except going
        // directly back along v is strictly interior.
        left_v.abs() > eps_vd || v.dot(d) < 0.0
    }
}

fn point_in_triangle_inclusive(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let area2 = (b - a).perp_dot(c - a);
    let (a, b, c) = if area2 < 0.0 { (a, c, b) } else { (a, b, c) };
    let eps = 1e-7 * area2.abs().max(1e-9);
    (b - a).perp_dot(p - a) >= -eps
        && (c - b).perp_dot(p - b) >= -eps
        && (a - c).perp_dot(p - c) >= -eps
}

#[cfg(test)]
pub(super) fn point_in_ring(p: Vec2, ring: &[Vec2]) -> bool {
    let mut inside = false;
    let mut j = ring.len() - 1;
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[j]);
        if (a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Selects a mutually visible ring index for bridging `hole[mi]` into `ring`
/// using David Eberly's `+X` ray intersection algorithm with local interior
/// cone disambiguation for duplicate anchor vertices.
fn find_bridge_index(
    ring: &[(Vec2, (usize, usize))],
    hole: &[Vec2],
    mi: usize,
    pending: &[&[Vec2]],
) -> usize {
    let n = ring.len();
    let m = hole[mi];
    let h_len = hole.len();
    let h_prev = hole[(mi + h_len - 1) % h_len];
    let h_next = hole[(mi + 1) % h_len];

    let ring_in_cone = |c: usize| -> bool {
        in_cone(
            ring[(c + n - 1) % n].0,
            ring[c].0,
            ring[(c + 1) % n].0,
            m,
        )
    };

    let bridge_clear = |c: usize| -> bool {
        let v = ring[c].0;
        if same(v, m) || !ring_in_cone(c) || !in_cone(h_prev, m, h_next, v) {
            return false;
        }
        if (0..n).any(|i| segments_block(m, v, ring[i].0, ring[(i + 1) % n].0)) {
            return false;
        }
        if (0..h_len).any(|i| segments_block(m, v, hole[i], hole[(i + 1) % h_len])) {
            return false;
        }
        for h in pending {
            if (0..h.len()).any(|i| segments_block(m, v, h[i], h[(i + 1) % h.len()])) {
                return false;
            }
        }
        true
    };

    let pick_copy_at = |target: Vec2| -> Option<usize> {
        (0..n).find(|&c| same(ring[c].0, target) && bridge_clear(c))
    };

    // Cast a horizontal ray in the +X direction from M to find the closest
    // edge intersection on `ring`.
    let mut best_hit: Option<(usize, f32)> = None;
    for i in 0..n {
        let a = ring[i].0;
        let b = ring[(i + 1) % n].0;
        let dy = b.y - a.y;
        let ix = if dy.abs() <= 1e-7 {
            if (a.y - m.y).abs() <= 1e-7 && a.x.max(b.x) >= m.x - 1e-6 {
                a.x.min(b.x).max(m.x)
            } else {
                continue;
            }
        } else if (a.y <= m.y && b.y >= m.y) || (b.y <= m.y && a.y >= m.y) {
            let x = a.x + (m.y - a.y) * (b.x - a.x) / dy;
            if x < m.x - 1e-6 {
                continue;
            }
            x
        } else {
            continue;
        };
        if best_hit.is_none_or(|(_, prev_x)| ix < prev_x) {
            best_hit = Some((i, ix));
        }
    }

    if let Some((edge_i, hit_ix)) = best_hit {
        let a = ring[edge_i].0;
        let b = ring[(edge_i + 1) % n].0;
        let hit_pt = Vec2::new(hit_ix, m.y);

        // Direct vertex hit along the +X ray.
        if same(hit_pt, a) {
            if let Some(c) = pick_copy_at(a) {
                return c;
            }
        }
        if same(hit_pt, b) {
            if let Some(c) = pick_copy_at(b) {
                return c;
            }
        }

        // Otherwise form triangle (M, I, P) with P = rightmost endpoint of hit edge.
        let p = if a.x >= b.x { a } else { b };
        let mut best_reflex: Option<(Vec2, f32, f32)> = None;
        for r in 0..n {
            let q = ring[r].0;
            if same(q, m) || same(q, p) {
                continue;
            }
            let prev = ring[(r + n - 1) % n].0;
            let next = ring[(r + 1) % n].0;
            // Reflex, flat, or spike vertices can intrude into (M, I, P).
            if (q - prev).perp_dot(next - q) > 1e-9 {
                continue;
            }
            if !point_in_triangle_inclusive(q, m, hit_pt, p) {
                continue;
            }
            let dx = (q.x - m.x).max(1e-9);
            let slope = (q.y - m.y).abs() / dx;
            let dist_sq = q.distance_squared(m);
            let better = best_reflex.is_none_or(|(_, bs, bd)| {
                (slope - bs).abs() > 1e-6 && slope < bs
                    || ((slope - bs).abs() <= 1e-6 && dist_sq < bd)
            });
            if better {
                best_reflex = Some((q, slope, dist_sq));
            }
        }

        let target = best_reflex.map_or(p, |(q, _, _)| q);
        if let Some(c) = pick_copy_at(target) {
            return c;
        }
    }

    // Fallback: closest ring index that satisfies both interior cones and
    // non-grazing segment clearance.
    let mut candidates: Vec<usize> = (0..n).collect();
    candidates.sort_by(|&a, &b| {
        ring[a]
            .0
            .distance_squared(m)
            .total_cmp(&ring[b].0.distance_squared(m))
    });
    candidates
        .iter()
        .copied()
        .find(|&c| bridge_clear(c))
        .or_else(|| candidates.iter().copied().find(|&c| ring_in_cone(c)))
        .unwrap_or(candidates[0])
}

/// Merged outer ring + holes: points, the `(ring, vertex)` each came from and
/// triangle indices into the points.
pub(crate) struct Triangulation {
    pub points: Vec<Vec2>,
    pub source: Vec<(usize, usize)>,
    pub indices: Vec<u32>,
}

/// Triangulates `outer` (counter-clockwise) with `holes` (clockwise) by
/// bridging each hole to the outer ring and ear clipping the result.
pub(crate) fn triangulate_with_holes(outer: &[Vec2], holes: &[&[Vec2]]) -> Triangulation {
    let mut ring: Vec<(Vec2, (usize, usize))> =
        outer.iter().enumerate().map(|(i, p)| (*p, (0, i))).collect();

    // Bridge right-most holes first so earlier bridges never block later ones.
    let mut order: Vec<usize> = (0..holes.len()).collect();
    let rightmost_of = |h: &[Vec2]| {
        let mi = (0..h.len())
            .max_by(|&a, &b| {
                h[a].x
                    .total_cmp(&h[b].x)
                    .then_with(|| h[a].y.total_cmp(&h[b].y))
            })
            .unwrap_or(0);
        (mi, h[mi])
    };
    order.sort_by(|&a, &b| {
        let (_, pa) = rightmost_of(holes[a]);
        let (_, pb) = rightmost_of(holes[b]);
        pb.x.total_cmp(&pa.x).then_with(|| pb.y.total_cmp(&pa.y))
    });

    for (done, &hi) in order.iter().enumerate() {
        let hole = holes[hi];
        let (mi, _) = rightmost_of(hole);
        let pending: Vec<&[Vec2]> = order[done + 1..].iter().map(|&k| holes[k]).collect();
        let ci = find_bridge_index(&ring, hole, mi, &pending);

        let anchor = ring[ci];
        let mut merged: Vec<(Vec2, (usize, usize))> = ring[..=ci].to_vec();
        for k in 0..=hole.len() {
            let idx = (mi + k) % hole.len();
            merged.push((hole[idx], (hi + 1, idx)));
        }
        merged.push(anchor);
        merged.extend_from_slice(&ring[ci + 1..]);
        ring = merged;
    }

    let points: Vec<Vec2> = ring.iter().map(|r| r.0).collect();
    let source: Vec<(usize, usize)> = ring.iter().map(|r| r.1).collect();
    let indices = ear_clip(&points);
    Triangulation { points, source, indices }
}

/// Exact-sign 2D orientation predicate in `f64` for `f32` coordinates.
#[inline]
fn orient2d(a: Vec2, b: Vec2, c: Vec2) -> f64 {
    let (ax, ay) = (a.x as f64, a.y as f64);
    let (bx, by) = (b.x as f64, b.y as f64);
    let (cx, cy) = (c.x as f64, c.y as f64);
    (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
}

/// Sine of the turn angle below which a vertex counts as near-collinear when
/// prioritising well-conditioned ears.
const FLAT_SIN: f64 = 1e-6;

/// Spatial grid indexing non-well-conditioned (reflex and near-collinear)
/// vertices for fast ear-blocker queries.
struct ReflexGrid {
    lo: Vec2,
    inv_cell: Vec2,
    dim: usize,
    cells: Vec<Vec<usize>>,
    /// Cell index currently holding each vertex (`usize::MAX` if not indexed).
    slot: Vec<usize>,
}

impl ReflexGrid {
    fn new(pts: &[Vec2], lo: Vec2, hi: Vec2) -> Self {
        let n = pts.len();
        let dim = ((n as f64).sqrt().ceil() as usize).clamp(4, 64);
        let span = (hi - lo).max(Vec2::splat(1e-6));
        let inv_cell = Vec2::new(dim as f32 / span.x, dim as f32 / span.y);
        Self {
            lo,
            inv_cell,
            dim,
            cells: vec![Vec::new(); dim * dim],
            slot: vec![usize::MAX; n],
        }
    }

    #[inline]
    fn cell_coords(&self, p: Vec2) -> (usize, usize) {
        let gx = (((p.x - self.lo.x) * self.inv_cell.x).floor() as isize)
            .clamp(0, self.dim as isize - 1) as usize;
        let gy = (((p.y - self.lo.y) * self.inv_cell.y).floor() as isize)
            .clamp(0, self.dim as isize - 1) as usize;
        (gx, gy)
    }

    #[inline]
    fn insert(&mut self, v: usize, p: Vec2) {
        if self.slot[v] != usize::MAX {
            return;
        }
        let (gx, gy) = self.cell_coords(p);
        let ci = gy * self.dim + gx;
        self.cells[ci].push(v);
        self.slot[v] = ci;
    }

    #[inline]
    fn remove(&mut self, v: usize) {
        let ci = self.slot[v];
        if ci == usize::MAX {
            return;
        }
        let cell = &mut self.cells[ci];
        if let Some(pos) = cell.iter().position(|&x| x == v) {
            cell.swap_remove(pos);
        }
        self.slot[v] = usize::MAX;
    }

    fn count_blockers(
        &self,
        pts: &[Vec2],
        alive: &[bool],
        p: usize,
        c: usize,
        nx: usize,
        eps: f64,
        relaxed: bool,
        first_only: bool,
    ) -> usize {
        let (a, b, d) = (pts[p], pts[c], pts[nx]);
        let tri_lo = a.min(b).min(d);
        let tri_hi = a.max(b).max(d);
        let (x0, y0) = self.cell_coords(tri_lo);
        let (x1, y1) = self.cell_coords(tri_hi);
        let mut count = 0;
        for gy in y0..=y1 {
            let row = gy * self.dim;
            for gx in x0..=x1 {
                for &r in &self.cells[row + gx] {
                    if !alive[r] || r == p || r == c || r == nx {
                        continue;
                    }
                    let q = pts[r];
                    if same(q, a) || same(q, b) || same(q, d) {
                        continue;
                    }
                    let s1 = orient2d(a, b, q);
                    let s2 = orient2d(b, d, q);
                    let s3 = orient2d(d, a, q);
                    let inside = if relaxed {
                        s1 > eps && s2 > eps && s3 > eps
                    } else {
                        s1 >= 0.0 && s2 >= 0.0 && s3 >= 0.0
                    };
                    if inside {
                        count += 1;
                        if first_only {
                            return count;
                        }
                    }
                }
            }
        }
        count
    }
}

/// Ear clipping for a counter-clockwise ring that may contain bridge
/// duplicates, backed by a doubly-linked list and a 2D spatial reflex grid.
pub(super) fn ear_clip(pts: &[Vec2]) -> Vec<u32> {
    let n = pts.len();
    let mut out = Vec::with_capacity(n.saturating_sub(2) * 3);
    if n < 3 {
        return out;
    }
    let (lo, hi) = pts
        .iter()
        .fold((Vec2::splat(f32::MAX), Vec2::splat(f32::MIN)), |(l, h), p| {
            (l.min(*p), h.max(*p))
        });
    let scale = (hi - lo).max_element().max(1e-6) as f64;
    let eps = 1e-7 * scale * scale;

    let mut prev: Vec<usize> = (0..n).map(|i| (i + n - 1) % n).collect();
    let mut next: Vec<usize> = (0..n).map(|i| (i + 1) % n).collect();
    let mut alive = vec![true; n];
    let mut remaining = n;

    let mut cross = vec![0.0_f64; n];
    let mut well_cond = vec![false; n];
    let mut pos_f32 = vec![false; n];
    let mut grid = ReflexGrid::new(pts, lo, hi);

    let update_vertex = |v: usize,
                         prev: &[usize],
                         next: &[usize],
                         cross: &mut [f64],
                         well_cond: &mut [bool],
                         pos_f32: &mut [bool],
                         grid: &mut ReflexGrid| {
        let p = prev[v];
        let nx = next[v];
        let c_val = orient2d(pts[p], pts[v], pts[nx]);
        let p32 = (pts[v] - pts[p]).perp_dot(pts[nx] - pts[p]) > 0.0;
        let local = (pts[v] - pts[p]).length() as f64 * (pts[nx] - pts[v]).length() as f64;
        let wc = c_val > eps.max(FLAT_SIN * local) && p32;
        cross[v] = c_val;
        well_cond[v] = wc;
        pos_f32[v] = c_val > 0.0 && p32;
        if wc {
            grid.remove(v);
        } else {
            grid.insert(v, pts[v]);
        }
    };

    for v in 0..n {
        update_vertex(v, &prev, &next, &mut cross, &mut well_cond, &mut pos_f32, &mut grid);
    }

    let remove_node = |v: usize,
                       prev: &mut [usize],
                       next: &mut [usize],
                       alive: &mut [bool],
                       remaining: &mut usize,
                       cross: &mut [f64],
                       well_cond: &mut [bool],
                       pos_f32: &mut [bool],
                       grid: &mut ReflexGrid|
     -> usize {
        let p = prev[v];
        let nx = next[v];
        next[p] = nx;
        prev[nx] = p;
        alive[v] = false;
        *remaining -= 1;
        grid.remove(v);
        if *remaining >= 3 {
            update_vertex(p, prev, next, cross, well_cond, pos_f32, grid);
            update_vertex(nx, prev, next, cross, well_cond, pos_f32, grid);
        }
        p
    };

    // Initial pass to collapse consecutive duplicates and 180-degree fold-back spikes.
    let mut head = 0usize;
    let mut scan_left = remaining;
    let mut cur = head;
    while remaining > 3 && scan_left > 0 {
        let p = prev[cur];
        let nx = next[cur];
        if same(pts[p], pts[cur]) || same(pts[p], pts[nx]) {
            head = remove_node(
                cur,
                &mut prev,
                &mut next,
                &mut alive,
                &mut remaining,
                &mut cross,
                &mut well_cond,
                &mut pos_f32,
                &mut grid,
            );
            cur = head;
            scan_left = remaining;
        } else {
            cur = nx;
            scan_left -= 1;
        }
    }

    let collapse_local_spikes = |start_node: usize,
                                 prev: &mut [usize],
                                 next: &mut [usize],
                                 alive: &mut [bool],
                                 remaining: &mut usize,
                                 cross: &mut [f64],
                                 well_cond: &mut [bool],
                                 pos_f32: &mut [bool],
                                 grid: &mut ReflexGrid|
     -> usize {
        let mut anchor = start_node;
        loop {
            if *remaining <= 3 {
                return anchor;
            }
            let candidates = [anchor, next[anchor], prev[anchor]];
            let mut removed = false;
            for v in candidates {
                if !alive[v] {
                    continue;
                }
                let p = prev[v];
                let nx = next[v];
                if same(pts[p], pts[v]) || same(pts[p], pts[nx]) {
                    anchor = remove_node(
                        v, prev, next, alive, remaining, cross, well_cond, pos_f32, grid,
                    );
                    removed = true;
                    break;
                }
            }
            if !removed {
                return anchor;
            }
        }
    };

    // Main ear-clipping loop: scan from `head`, preferring well-conditioned clean ears.
    while remaining > 3 {
        head = collapse_local_spikes(
            head,
            &mut prev,
            &mut next,
            &mut alive,
            &mut remaining,
            &mut cross,
            &mut well_cond,
            &mut pos_f32,
            &mut grid,
        );
        if remaining <= 3 {
            break;
        }

        // Fast path: scan once around the ring for a well-conditioned zero-blocker ear.
        let mut chosen: Option<usize> = None;
        let mut v = head;
        for _ in 0..remaining {
            if well_cond[v]
                && grid.count_blockers(pts, &alive, prev[v], v, next[v], eps, false, true) == 0
            {
                chosen = Some(v);
                break;
            }
            v = next[v];
        }

        // Fallback ladder only when no strict well-conditioned ear exists.
        if chosen.is_none() {
            let mut best_relaxed_wc = None;
            let mut best_strict_pos = None;
            let mut best_relaxed_pos = None;
            let mut best_min_blockers: Option<(usize, usize, f64)> = None;
            let mut v = head;
            for _ in 0..remaining {
                let (p, nx) = (prev[v], next[v]);
                if well_cond[v] && best_relaxed_wc.is_none() {
                    if grid.count_blockers(pts, &alive, p, v, nx, eps, true, true) == 0 {
                        best_relaxed_wc = Some(v);
                        break;
                    }
                }
                if pos_f32[v] {
                    if best_strict_pos.is_none()
                        && grid.count_blockers(pts, &alive, p, v, nx, eps, false, true) == 0
                    {
                        best_strict_pos = Some(v);
                    } else if best_relaxed_pos.is_none()
                        && grid.count_blockers(pts, &alive, p, v, nx, eps, true, true) == 0
                    {
                        best_relaxed_pos = Some(v);
                    } else {
                        let b = grid.count_blockers(pts, &alive, p, v, nx, eps, true, false);
                        let better = match best_min_blockers {
                            None => true,
                            Some((_, bb, bc)) => b < bb || (b == bb && cross[v] > bc),
                        };
                        if better {
                            best_min_blockers = Some((v, b, cross[v]));
                        }
                    }
                }
                v = nx;
            }
            chosen = best_relaxed_wc
                .or(best_strict_pos)
                .or(best_relaxed_pos)
                .or_else(|| best_min_blockers.map(|(v, _, _)| v));
        }

        match chosen {
            Some(v) => {
                let (p, nx) = (prev[v], next[v]);
                out.extend_from_slice(&[p as u32, v as u32, nx as u32]);
                head = remove_node(
                    v,
                    &mut prev,
                    &mut next,
                    &mut alive,
                    &mut remaining,
                    &mut cross,
                    &mut well_cond,
                    &mut pos_f32,
                    &mut grid,
                );
            }
            None => {
                // No convex vertex left: drop the flattest remaining vertex.
                let mut drop_v = head;
                let mut min_abs = cross[head].abs();
                let mut v = next[head];
                for _ in 1..remaining {
                    let a = cross[v].abs();
                    if a < min_abs {
                        min_abs = a;
                        drop_v = v;
                    }
                    v = next[v];
                }
                head = remove_node(
                    drop_v,
                    &mut prev,
                    &mut next,
                    &mut alive,
                    &mut remaining,
                    &mut cross,
                    &mut well_cond,
                    &mut pos_f32,
                    &mut grid,
                );
            }
        }
    }

    if remaining == 3 {
        let a = head;
        let b = next[a];
        let c = next[b];
        if orient2d(pts[a], pts[b], pts[c]) > 0.0
            && (pts[b] - pts[a]).perp_dot(pts[c] - pts[a]) > 0.0
        {
            out.extend_from_slice(&[a as u32, b as u32, c as u32]);
        }
    }
    out
}

