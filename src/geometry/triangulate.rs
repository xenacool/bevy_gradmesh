use super::{SMOOTH_COS, WHITE};
use bevy::math::Vec2;

// --- 2D ring helpers ---

pub(super) fn signed_area(ring: &[Vec2]) -> f32 {
    (0..ring.len())
        .map(|i| ring[i].perp_dot(ring[(i + 1) % ring.len()]))
        .sum::<f32>()
        * 0.5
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

fn segments_cross(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool {
    let o = |p: Vec2, q: Vec2, r: Vec2| (q - p).perp_dot(r - p);
    let (o1, o2, o3, o4) = (o(a, b, c), o(a, b, d), o(c, d, a), o(c, d, b));
    ((o1 > 1e-9 && o2 < -1e-9) || (o1 < -1e-9 && o2 > 1e-9))
        && ((o3 > 1e-9 && o4 < -1e-9) || (o3 < -1e-9 && o4 > 1e-9))
}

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
    let max_x = |h: &[Vec2]| h.iter().map(|p| p.x).fold(f32::MIN, f32::max);
    order.sort_by(|&a, &b| max_x(holes[b]).total_cmp(&max_x(holes[a])));

    for (done, &hi) in order.iter().enumerate() {
        let hole = holes[hi];
        let mi = (0..hole.len())
            .max_by(|&a, &b| hole[a].x.total_cmp(&hole[b].x))
            .unwrap_or(0);
        let m = hole[mi];
        let pending: Vec<&[Vec2]> = order[done + 1..].iter().map(|&k| holes[k]).collect();

        let mut candidates: Vec<usize> = (0..ring.len()).collect();
        candidates.sort_by(|&a, &b| {
            ring[a].0.distance_squared(m).total_cmp(&ring[b].0.distance_squared(m))
        });
        let clear = |v: Vec2| -> bool {
            let blocked = |a: Vec2, b: Vec2| {
                !(same(a, v) || same(b, v) || same(a, m) || same(b, m)) && segments_cross(m, v, a, b)
            };
            let n = ring.len();
            if (0..n).any(|i| blocked(ring[i].0, ring[(i + 1) % n].0)) {
                return false;
            }
            let own = hole.len();
            if (0..own).any(|i| blocked(hole[i], hole[(i + 1) % own])) {
                return false;
            }
            for h in &pending {
                if (0..h.len()).any(|i| blocked(h[i], h[(i + 1) % h.len()])) {
                    return false;
                }
            }
            let mid = (m + v) * 0.5;
            let ring_pts: Vec<Vec2> = ring.iter().map(|r| r.0).collect();
            point_in_ring(mid, &ring_pts) && !point_in_ring(mid, hole)
        };
        let ci = candidates
            .iter()
            .copied()
            .find(|&c| clear(ring[c].0))
            .unwrap_or(candidates[0]);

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

/// Sine of the turn angle below which a vertex counts as collinear with its
/// neighbours however long the edges are.
const FLAT_SIN: f32 = 1e-6;

/// Ear clipping for a counter-clockwise ring that may contain bridge
/// duplicates.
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
    let scale = (hi - lo).max_element().max(1e-6);
    let eps = 1e-7 * scale * scale;

    let mut idx: Vec<usize> = (0..n).collect();
    let mut start = 0;
    while idx.len() > 3 {
        let len = idx.len();
        let at = |i: usize| (idx[(i + len - 1) % len], idx[i], idx[(i + 1) % len]);
        let crosses: Vec<f32> = (0..len)
            .map(|i| {
                let (p, c, nx) = at(i);
                (pts[c] - pts[p]).perp_dot(pts[nx] - pts[c])
            })
            .collect();

        // Zero-area spikes and (near-)collinear vertices carry no triangle; the
        // tolerance follows the local edge lengths as well as the polygon size.
        let flat = (0..len).find(|&i| {
            let (p, c, nx) = at(i);
            let local = (pts[c] - pts[p]).length() * (pts[nx] - pts[c]).length();
            crosses[i].abs() <= eps.max(FLAT_SIN * local)
        });
        if let Some(i) = flat {
            idx.remove(i);
            continue;
        }

        // Only reflex vertices can end up inside an ear.
        let reflex: Vec<usize> = (0..len).filter(|&i| crosses[i] < 0.0).collect();
        // Blockers of the ear at `i`: exact boundary-inclusive when `relaxed`
        // is false, strictly interior by more than `eps` when it is true.
        let blockers = |i: usize, relaxed: bool, first_only: bool| -> usize {
            let (p, _, nx) = at(i);
            let (a, b, d) = (pts[p], pts[at(i).1], pts[nx]);
            let mut count = 0;
            for &r in &reflex {
                if r == i || r == (i + 1) % len || r == (i + len - 1) % len {
                    continue;
                }
                let q = pts[idx[r]];
                if same(q, a) || same(q, b) || same(q, d) {
                    continue;
                }
                let s = |u: Vec2, v: Vec2| (v - u).perp_dot(q - u);
                let (s1, s2, s3) = (s(a, b), s(b, d), s(d, a));
                let inside = if relaxed {
                    s1 > eps && s2 > eps && s3 > eps
                } else {
                    s1 >= 0.0 && s2 >= 0.0 && s3 >= 0.0
                };
                if inside {
                    count += 1;
                    if first_only {
                        break;
                    }
                }
            }
            count
        };

        // Ladder: a clean ear, then an ear blocked only by points on its
        // boundary, then the convex vertex that cuts the fewest points. A fan
        // across a non-convex remainder is never emitted.
        let order = || (0..len).map(|k| (start + k) % len);
        let ear = order()
            .find(|&i| crosses[i] > 0.0 && blockers(i, false, true) == 0)
            .or_else(|| order().find(|&i| crosses[i] > 0.0 && blockers(i, true, true) == 0))
            .or_else(|| {
                order()
                    .filter(|&i| crosses[i] > 0.0)
                    .min_by(|&x, &y| {
                        blockers(x, true, false)
                            .cmp(&blockers(y, true, false))
                            .then(crosses[y].total_cmp(&crosses[x]))
                    })
            });
        match ear {
            Some(i) => {
                let (p, c, nx) = at(i);
                out.extend_from_slice(&[p as u32, c as u32, nx as u32]);
                idx.remove(i);
                start = i.saturating_sub(1);
            }
            None => {
                // No convex vertex left: the remainder has no area to fill.
                let i = (0..len)
                    .min_by(|&x, &y| crosses[x].abs().total_cmp(&crosses[y].abs()))
                    .unwrap_or(0);
                idx.remove(i);
            }
        }
    }
    if idx.len() == 3 {
        let (a, b, c) = (pts[idx[0]], pts[idx[1]], pts[idx[2]]);
        if (b - a).perp_dot(c - b).abs() > eps {
            out.extend_from_slice(&[idx[0] as u32, idx[1] as u32, idx[2] as u32]);
        }
    }
    out
}

