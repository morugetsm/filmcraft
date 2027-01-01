//! Effect masks (Premiere's per-effect masks: ellipse, 4-point polygon or rounded rectangle,
//! free-draw Bézier).
//!
//! Every mask is a closed cubic Bézier path in **clip pixel space** (full-resolution source
//! pixels, the space of effect point parameters). An ellipse is four smooth vertices with circular
//! tangents, a polygon is vertices with zero-length tangents and a rounded corner is a pair of
//! vertices joined by a circular-arc cubic ([`MaskPath::with_rounded_corners`]), so all the tools
//! produce the same [`MaskPath`] and the same rasterizer, keyframe interpolation and tracker apply
//! to each.
//!
//! Mask Path, Position, Size and Anchor are independent keyframable parameters. Position places
//! the anchor in clip pixels; Size gives the mask dimensions in clip pixels. Feather, Opacity and
//! Expansion control coverage, with Inverted and [`MaskMode`] controlling combination. Coverage
//! is computed by `filmcraft_render::mask`.

use filmcraft_geom::{Affine, Vec2};
use serde::{Deserialize, Serialize};

use crate::effect::{ParamDef, ParamKind};
use crate::keyframe::{Param, ParamValue};

/// Circle tangent length for a 4-segment cubic approximation of a quarter circle.
pub const KAPPA: f64 = 0.552_284_749_830_793_4;

/// One path vertex with its incoming/outgoing Bézier tangents (relative to `p`; zero = corner).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MaskVertex {
    pub p: Vec2,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub t_in: Vec2,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub t_out: Vec2,
}

fn is_zero(v: &Vec2) -> bool {
    v.x == 0.0 && v.y == 0.0
}

impl MaskVertex {
    pub fn corner(p: Vec2) -> Self {
        Self { p, t_in: Vec2::ZERO, t_out: Vec2::ZERO }
    }
    /// A smooth vertex with mirrored tangents (`t_out = t`, `t_in = -t`).
    pub fn smooth(p: Vec2, t: Vec2) -> Self {
        Self { p, t_in: t * -1.0, t_out: t }
    }
    pub fn is_corner(&self) -> bool {
        is_zero(&self.t_in) && is_zero(&self.t_out)
    }
}

/// A closed cubic Bézier path (an open path is drawn but still filled as if closed).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MaskPath {
    pub vertices: Vec<MaskVertex>,
    #[serde(default = "yes")]
    pub closed: bool,
}

fn yes() -> bool {
    true
}

impl MaskPath {
    /// An axis-aligned ellipse (four smooth vertices: top, right, bottom, left).
    pub fn ellipse(center: Vec2, radius: Vec2) -> Self {
        let (rx, ry) = (radius.x, radius.y);
        let k = KAPPA;
        let v = vec![
            MaskVertex::smooth(center + Vec2::new(0.0, -ry), Vec2::new(rx * k, 0.0)),
            MaskVertex::smooth(center + Vec2::new(rx, 0.0), Vec2::new(0.0, ry * k)),
            MaskVertex::smooth(center + Vec2::new(0.0, ry), Vec2::new(-rx * k, 0.0)),
            MaskVertex::smooth(center + Vec2::new(-rx, 0.0), Vec2::new(0.0, -ry * k)),
        ];
        Self { vertices: v, closed: true }
    }
    /// A polygon through `points` (corner vertices).
    pub fn polygon(points: &[Vec2]) -> Self {
        Self { vertices: points.iter().map(|p| MaskVertex::corner(*p)).collect(), closed: true }
    }
    /// An axis-aligned rectangle (Premiere's 4-point polygon mask default).
    pub fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Self {
        Self::polygon(&[Vec2::new(x0, y0), Vec2::new(x1, y0), Vec2::new(x1, y1), Vec2::new(x0, y1)])
    }

    /// An axis-aligned rectangle with corners rounded by `radius` (Premiere 26's rounded
    /// rectangle mask). `radius` ≤ 0 (or not finite) gives the plain 4-point [`MaskPath::rect`].
    pub fn rounded_rect(x0: f64, y0: f64, x1: f64, y1: f64, radius: f64) -> Self {
        let r = Self::rect(x0, y0, x1, y1);
        if radius.is_finite() && radius > 0.0 { r.with_rounded_corners(radius, &[0, 1, 2, 3]) } else { r }
    }

    /// Indices of the sharp corners [`MaskPath::with_rounded_corners`] can round: corner vertices
    /// of a closed path whose two segments are straight lines.
    pub fn roundable_corners(&self) -> Vec<usize> {
        let n = self.vertices.len();
        if !self.closed || n < 3 {
            return Vec::new();
        }
        (0..n)
            .filter(|&i| {
                let (Some(prev), Some(v), Some(next)) = (self.vertices.get((i + n - 1) % n), self.vertices.get(i), self.vertices.get((i + 1) % n)) else {
                    return false;
                };
                v.is_corner() && is_zero(&prev.t_out) && is_zero(&next.t_in)
            })
            .collect()
    }

    /// The path with each listed corner replaced by a circular fillet of `radius`: two vertices on
    /// the adjacent edges joined by a cubic arc (handles `4/3·tan(φ/4)·r` for a turn of φ, so a
    /// right angle gets the [`KAPPA`] quarter circle). The fillet is shrunk so it never takes more
    /// than half of either edge. Every listed roundable corner ([`MaskPath::roundable_corners`])
    /// becomes two vertices, coincident when its geometry is degenerate (a straight or reversing
    /// corner, a zero-length edge), so applying the same list to each keyframe of an animated path
    /// keeps the vertex counts equal. Other indices (out of range, curved, repeated) are left alone.
    pub fn with_rounded_corners(&self, radius: f64, corners: &[usize]) -> Self {
        let n = self.vertices.len();
        let mut round = vec![false; n];
        for &i in corners {
            if let Some(r) = round.get_mut(i) {
                *r = true;
            }
        }
        let roundable = self.roundable_corners();
        round.iter_mut().enumerate().for_each(|(i, r)| *r &= roundable.binary_search(&i).is_ok());
        let radius = if radius.is_finite() { radius.clamp(0.0, 1e7) } else { 0.0 };
        let mut vertices = Vec::with_capacity(n.saturating_mul(2));
        for (i, v) in self.vertices.iter().enumerate() {
            if !round.get(i).copied().unwrap_or(false) {
                vertices.push(*v);
                continue;
            }
            let (Some(prev), Some(next)) = (self.vertices.get((i + n - 1) % n), self.vertices.get((i + 1) % n)) else {
                vertices.push(*v);
                continue;
            };
            let (a, b) = (v.p - prev.p, next.p - v.p);
            let (la, lb) = (a.length(), b.length());
            let fillet = (la > 1e-9 && lb > 1e-9 && radius > 0.0).then(|| (a * (1.0 / la), b * (1.0 / lb))).and_then(|(u, w)| {
                // turn angle φ between the incoming and outgoing directions
                let phi = (u.x * w.x + u.y * w.y).clamp(-1.0, 1.0).acos();
                if !(1e-6..std::f64::consts::PI - 1e-6).contains(&phi) {
                    return None;
                }
                let tan_half = (phi / 2.0).tan();
                let d = (radius * tan_half).min(la / 2.0).min(lb / 2.0);
                let r = d / tan_half;
                let h = 4.0 / 3.0 * (phi / 4.0).tan() * r;
                Some((u, w, d, h))
            });
            match fillet {
                Some((u, w, d, h)) => {
                    vertices.push(MaskVertex { p: v.p - u * d, t_in: Vec2::ZERO, t_out: u * h });
                    vertices.push(MaskVertex { p: v.p + w * d, t_in: w * -h, t_out: Vec2::ZERO });
                }
                None => {
                    vertices.push(MaskVertex::corner(v.p));
                    vertices.push(MaskVertex::corner(v.p));
                }
            }
        }
        Self { vertices, closed: self.closed }
    }

    pub fn len(&self) -> usize {
        self.vertices.len()
    }
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
    }

    /// The path with every point and tangent mapped by `m` (tangents by its linear part).
    pub fn transformed(&self, m: &Affine) -> Self {
        let lin = Affine { e: 0.0, f: 0.0, ..*m };
        Self {
            vertices: self.vertices.iter().map(|v| MaskVertex { p: m.apply(v.p), t_in: lin.apply(v.t_in), t_out: lin.apply(v.t_out) }).collect(),
            closed: self.closed,
        }
    }

    /// Mean of the vertex positions.
    pub fn centroid(&self) -> Vec2 {
        if self.vertices.is_empty() {
            return Vec2::ZERO;
        }
        let s = self.vertices.iter().fold(Vec2::ZERO, |a, v| a + v.p);
        s * (1.0 / self.vertices.len() as f64)
    }

    /// Bounding box of the control polygon (contains the curve): (min, max).
    pub fn bounds(&self) -> (Vec2, Vec2) {
        let mut lo = Vec2::new(f64::INFINITY, f64::INFINITY);
        let mut hi = Vec2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
        for v in &self.vertices {
            for q in [v.p, v.p + v.t_in, v.p + v.t_out] {
                lo = Vec2::new(lo.x.min(q.x), lo.y.min(q.y));
                hi = Vec2::new(hi.x.max(q.x), hi.y.max(q.y));
            }
        }
        (lo, hi)
    }

    /// Cubic segments `(p0, c1, c2, p3)`; a closed path includes the last→first segment.
    pub fn segments(&self) -> Vec<[Vec2; 4]> {
        let n = self.vertices.len();
        if n < 2 {
            return Vec::new();
        }
        let count = if self.closed { n } else { n - 1 };
        (0..count)
            .map(|i| {
                let a = &self.vertices[i];
                let b = &self.vertices[(i + 1) % n];
                [a.p, a.p + a.t_out, b.p + b.t_in, b.p]
            })
            .collect()
    }

    /// Flatten to a polygon (closed implicitly) whose chords deviate from the curve by at most
    /// `tol` (same units as the path). Corner-only segments emit just their end point.
    pub fn flatten(&self, tol: f64) -> Vec<Vec2> {
        let mut out = Vec::new();
        let n = self.vertices.len();
        if n == 0 {
            return out;
        }
        out.push(self.vertices[0].p);
        // an open path is filled as if closed: flatten its closing segment too
        let segs = if self.closed || n < 2 {
            self.segments()
        } else {
            let mut s = self.segments();
            let (a, b) = (&self.vertices[n - 1], &self.vertices[0]);
            s.push([a.p, a.p + a.t_out, b.p + b.t_in, b.p]);
            s
        };
        let tol = tol.max(1e-4);
        for (i, [p0, c1, c2, p3]) in segs.iter().enumerate() {
            let last = i + 1 == segs.len();
            let straight = (*c1 - *p0).length() < 1e-12 && (*c2 - *p3).length() < 1e-12;
            if !straight {
                // Wang's bound on the number of chords for a cubic.
                let d1 = (*p0 - *c1 * 2.0 + *c2).length();
                let d2 = (*c1 - *c2 * 2.0 + *p3).length();
                let m = d1.max(d2);
                let steps = ((0.75 * m / tol).sqrt().ceil() as usize).clamp(1, 256);
                for k in 1..steps {
                    let t = k as f64 / steps as f64;
                    out.push(cubic(*p0, *c1, *c2, *p3, t));
                }
            }
            if !last {
                out.push(*p3);
            }
        }
        out
    }

    /// Flattened components for keyframe interpolation: `[x, y, in.x, in.y, out.x, out.y]` per vertex.
    pub fn components(&self) -> Vec<f64> {
        self.vertices.iter().flat_map(|v| [v.p.x, v.p.y, v.t_in.x, v.t_in.y, v.t_out.x, v.t_out.y]).collect()
    }
    /// Inverse of [`MaskPath::components`] (`closed` is taken from `self`).
    pub fn with_components(&self, c: &[f64]) -> Self {
        Self {
            vertices: c
                .as_chunks::<6>()
                .0
                .iter()
                .map(|k| MaskVertex { p: Vec2::new(k[0], k[1]), t_in: Vec2::new(k[2], k[3]), t_out: Vec2::new(k[4], k[5]) })
                .collect(),
            closed: self.closed,
        }
    }
}

/// Point on a cubic Bézier at `t`.
pub fn cubic(p0: Vec2, c1: Vec2, c2: Vec2, p3: Vec2, t: f64) -> Vec2 {
    let u = 1.0 - t;
    p0 * (u * u * u) + c1 * (3.0 * u * u * t) + c2 * (3.0 * u * t * t) + p3 * (t * t * t)
}

/// How a mask combines with the result of the masks above it (After Effects' mask modes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MaskMode {
    /// Ignored (kept for the user to switch back on).
    None,
    /// Union: `a + m − a·m`.
    #[default]
    Add,
    /// `a · (1 − m)`.
    Subtract,
    /// `a · m`.
    Intersect,
    /// `max(a, m)`.
    Lighten,
    /// `min(a, m)`.
    Darken,
    /// `a + m − 2·a·m`.
    Difference,
}

impl MaskMode {
    pub const ALL: [MaskMode; 7] =
        [MaskMode::None, MaskMode::Add, MaskMode::Subtract, MaskMode::Intersect, MaskMode::Lighten, MaskMode::Darken, MaskMode::Difference];
    pub fn label(self) -> &'static str {
        match self {
            MaskMode::None => "None",
            MaskMode::Add => "Add",
            MaskMode::Subtract => "Subtract",
            MaskMode::Intersect => "Intersect",
            MaskMode::Lighten => "Lighten",
            MaskMode::Darken => "Darken",
            MaskMode::Difference => "Difference",
        }
    }
    pub fn from_name(s: &str) -> Option<Self> {
        let s = s.to_ascii_lowercase();
        Self::ALL.into_iter().find(|m| m.label().to_ascii_lowercase() == s)
    }
    /// Shader / wire index.
    pub fn index(self) -> u32 {
        Self::ALL.iter().position(|m| *m == self).unwrap_or(1) as u32
    }
    /// Combine accumulated coverage `a` with this mask's coverage `m`.
    pub fn combine(self, a: f32, m: f32) -> f32 {
        match self {
            MaskMode::None => a,
            MaskMode::Add => a + m - a * m,
            MaskMode::Subtract => a * (1.0 - m),
            MaskMode::Intersect => a * m,
            MaskMode::Lighten => a.max(m),
            MaskMode::Darken => a.min(m),
            MaskMode::Difference => a + m - 2.0 * a * m,
        }
    }
    /// Starting value when this is the first active mask: additive modes start from nothing,
    /// subtractive ones from the full frame.
    pub fn start(self) -> f32 {
        match self {
            MaskMode::Subtract | MaskMode::Intersect | MaskMode::Darken => 1.0,
            _ => 0.0,
        }
    }
}

/// Mask tracking method (Premiere's wrench menu next to the tracking buttons).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrackMethod {
    Position,
    PositionRotation,
    #[default]
    PositionScaleRotation,
}

impl TrackMethod {
    pub const ALL: [TrackMethod; 3] = [TrackMethod::Position, TrackMethod::PositionRotation, TrackMethod::PositionScaleRotation];
    pub fn label(self) -> &'static str {
        match self {
            TrackMethod::Position => "Position",
            TrackMethod::PositionRotation => "Position & Rotation",
            TrackMethod::PositionScaleRotation => "Position, Scale & Rotation",
        }
    }
    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().replace([' ', '_', '-', '&', ','], "").as_str() {
            "position" => Some(TrackMethod::Position),
            "positionrotation" => Some(TrackMethod::PositionRotation),
            "positionscalerotation" => Some(TrackMethod::PositionScaleRotation),
            _ => None,
        }
    }
}

/// A mask on an effect instance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mask {
    pub name: String,
    /// Optional pivot in clip pixels for numeric size changes. `None` follows the current path center.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor: Option<Vec2>,
    /// Animated pivot values, kept separate so older projects' static `anchor` remains readable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_param: Option<Param>,
    /// Animated translation of the mask, independent of its path and size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position_param: Option<Param>,
    /// Animated X/Y dimensions in clip pixels, transformed around the mask anchor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_param: Option<Param>,
    /// Current numeric corner radius, in clip pixels.
    #[serde(default)]
    pub corner_radius: f64,
    /// Original path retained so a rounded mask's radius can be edited or reset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roundness_base: Option<Param>,
    /// `ParamValue::Path`.
    pub path: Param,
    /// Feather width in clip pixels (≥ 0).
    pub feather: Param,
    /// 0..100 %.
    pub opacity: Param,
    /// Clip pixels (negative shrinks).
    pub expansion: Param,
    #[serde(default)]
    pub inverted: bool,
    #[serde(default)]
    pub mode: MaskMode,
    #[serde(default)]
    pub track_method: TrackMethod,
    /// The colour range a mask may carry from schema v20 on (`craft-fcproj-format`'s `v19_to_v20`). This build
    /// does not apply it yet: it keeps the value as read, so saving the project writes it back unchanged instead of
    /// dropping it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<serde_json::Value>,
}

/// Mask parameter ids (keyframe commands address them with `"mask": n`).
pub const MASK_PARAMS: [&str; 7] = ["path", "position", "size", "anchor", "feather", "opacity", "expansion"];

impl Mask {
    pub fn new(name: impl Into<String>, path: MaskPath) -> Self {
        Self {
            name: name.into(),
            anchor: None,
            anchor_param: None,
            position_param: None,
            size_param: None,
            corner_radius: 0.0,
            roundness_base: None,
            path: Param::new(ParamValue::Path(path)),
            feather: Param::new(ParamValue::Float(10.0)),
            opacity: Param::new(ParamValue::Float(100.0)),
            expansion: Param::new(ParamValue::Float(0.0)),
            inverted: false,
            mode: MaskMode::Add,
            track_method: TrackMethod::default(),
            color: None,
        }
    }
    pub fn param(&self, id: &str) -> Option<&Param> {
        match id {
            "path" => Some(&self.path),
            "feather" => Some(&self.feather),
            "opacity" => Some(&self.opacity),
            "expansion" => Some(&self.expansion),
            "anchor" => self.anchor_param.as_ref(),
            "position" => self.position_param.as_ref(),
            "size" => self.size_param.as_ref(),
            _ => None,
        }
    }
    pub fn param_mut(&mut self, id: &str) -> Option<&mut Param> {
        match id {
            "path" => Some(&mut self.path),
            "feather" => Some(&mut self.feather),
            "opacity" => Some(&mut self.opacity),
            "expansion" => Some(&mut self.expansion),
            "anchor" => self.anchor_param.as_mut(),
            "position" => self.position_param.as_mut(),
            "size" => self.size_param.as_mut(),
            _ => None,
        }
    }
    pub fn path_at(&self, t: filmcraft_time::Tick) -> MaskPath {
        match self.path.value_at(t) {
            ParamValue::Path(p) => p,
            _ => MaskPath::default(),
        }
    }
    pub fn anchor_at(&self, t: filmcraft_time::Tick) -> Vec2 {
        let path = self.path_at(t);
        let (center, _, _) = path_bounds(&path);
        self.anchor_param
            .as_ref()
            .and_then(|param| match param.value_at(t) {
                ParamValue::Vec2(point) if point.x.is_finite() && point.y.is_finite() && point.x.abs() <= 1.0e9 && point.y.abs() <= 1.0e9 => Some(point),
                _ => None,
            })
            .or_else(|| self.anchor.filter(|point| point.x.is_finite() && point.y.is_finite() && point.x.abs() <= 1.0e9 && point.y.abs() <= 1.0e9))
            .unwrap_or(center)
    }
    /// Position is the output location of the mask anchor, like a clip's Motion Position.
    pub fn position_at(&self, t: filmcraft_time::Tick) -> Vec2 {
        let (path_center, _, _) = path_bounds(&self.path_at(t));
        // The old static anchor field also served as the mask's initial position. Do not derive
        // Position from the animated Anchor parameter: that would make the two fields move as a
        // linked pair until Position happened to get its first keyframe.
        let default_position =
            self.anchor.filter(|point| point.x.is_finite() && point.y.is_finite() && point.x.abs() <= 1.0e9 && point.y.abs() <= 1.0e9).unwrap_or(path_center);
        self.position_param
            .as_ref()
            .and_then(|param| match param.value_at(t) {
                ParamValue::Vec2(point) if point.x.is_finite() && point.y.is_finite() && point.x.abs() <= 1.0e9 && point.y.abs() <= 1.0e9 => Some(point),
                _ => None,
            })
            .unwrap_or(default_position)
    }
    pub fn size_at(&self, t: filmcraft_time::Tick) -> Vec2 {
        let (_, width, height) = path_bounds(&self.path_at(t));
        self.size_param
            .as_ref()
            .and_then(|param| match param.value_at(t) {
                ParamValue::Vec2(size) if size.x.is_finite() && size.x > 0.0 && size.x <= 1.0e9 && size.y.is_finite() && size.y > 0.0 && size.y <= 1.0e9 => {
                    Some(size)
                }
                _ => None,
            })
            .unwrap_or(Vec2::new(width, height))
    }
    /// Clip-space bounds of the displayed path, expressed as centre and extent.
    pub fn bounds(path: &MaskPath) -> (Vec2, f64, f64) {
        path_bounds(path)
    }

    /// Resize around the opposite edge without rewriting the path or its tangents.
    /// Each side component is -1 (minimum), 0 (unchanged), or 1 (maximum).
    pub fn resized_geometry_at(&self, t: filmcraft_time::Tick, side: Vec2, delta: Vec2) -> Option<(Vec2, Vec2)> {
        let (center, width, height) = path_bounds(&self.transformed_path_at(t));
        let pos = self.position_at(t);
        let size = self.size_at(t);
        let axis = |center: f64, extent: f64, pos: f64, size: f64, side: f64, delta: f64| {
            if !extent.is_finite() || extent <= f64::EPSILON || !delta.is_finite() {
                return None;
            }
            if side == 0.0 {
                return Some((pos, size));
            }
            let fixed = center - side * extent * 0.5;
            let scale = (extent + side * delta).max(0.1) / extent;
            let next = fixed + (pos - fixed) * scale;
            let length = size * scale;
            (next.abs() <= 1.0e9 && length > 0.0 && length <= 1.0e9).then_some((next, length))
        };
        let (x, w) = axis(center.x, width, pos.x, size.x, side.x, delta.x)?;
        let (y, h) = axis(center.y, height, pos.y, size.y, side.y, delta.y)?;
        Some((Vec2::new(x, y), Vec2::new(w, h)))
    }

    pub fn size_scale_at(&self, t: filmcraft_time::Tick) -> Vec2 {
        let (_, width, height) = path_bounds(&self.path_at(t));
        let size = self.size_at(t);
        if !width.is_finite() || !height.is_finite() || width <= f64::EPSILON || height <= f64::EPSILON {
            return Vec2::new(1.0, 1.0);
        }
        let sx = size.x / width;
        let sy = size.y / height;
        Vec2::new(if sx.is_finite() && sx > 0.0 && sx <= 1.0e6 { sx } else { 1.0 }, if sy.is_finite() && sy > 0.0 && sy <= 1.0e6 { sy } else { 1.0 })
    }
    /// Mask path after its independent Position, Size and Anchor parameters are applied.
    pub fn transformed_path_at(&self, t: filmcraft_time::Tick) -> MaskPath {
        let mut path = self.path_at(t);
        let (_, width, height) = path_bounds(&path);
        if !width.is_finite() || !height.is_finite() || width <= f64::EPSILON || height <= f64::EPSILON {
            return path;
        }
        let anchor = self.anchor_at(t);
        let position = self.position_at(t);
        let scale = self.size_scale_at(t);
        for vertex in &mut path.vertices {
            vertex.p = Vec2::new(position.x + (vertex.p.x - anchor.x) * scale.x, position.y + (vertex.p.y - anchor.y) * scale.y);
            vertex.t_in = Vec2::new(vertex.t_in.x * scale.x, vertex.t_in.y * scale.y);
            vertex.t_out = Vec2::new(vertex.t_out.x * scale.x, vertex.t_out.y * scale.y);
        }
        if path.vertices.iter().all(|vertex| {
            vertex.p.x.is_finite()
                && vertex.p.y.is_finite()
                && vertex.t_in.x.is_finite()
                && vertex.t_in.y.is_finite()
                && vertex.t_out.x.is_finite()
                && vertex.t_out.y.is_finite()
        }) {
            path
        } else {
            self.path_at(t)
        }
    }
    /// Base-path coordinates corresponding to a point displayed after Position/Size/Anchor.
    pub fn base_point_from_transformed(&self, t: filmcraft_time::Tick, point: Vec2) -> Vec2 {
        let anchor = self.anchor_at(t);
        let position = self.position_at(t);
        let scale = self.size_scale_at(t);
        Vec2::new(anchor.x + (point.x - position.x) / scale.x, anchor.y + (point.y - position.y) / scale.y)
    }
    /// Base-path tangents corresponding to vectors in transformed clip space.
    pub fn base_vector_from_transformed(&self, t: filmcraft_time::Tick, vector: Vec2) -> Vec2 {
        let scale = self.size_scale_at(t);
        Vec2::new(vector.x / scale.x, vector.y / scale.y)
    }
    /// Convert a complete displayed path back into the independent Mask Path parameter space.
    pub fn base_path_from_transformed(&self, t: filmcraft_time::Tick, mut path: MaskPath) -> MaskPath {
        for vertex in &mut path.vertices {
            vertex.p = self.base_point_from_transformed(t, vertex.p);
            vertex.t_in = self.base_vector_from_transformed(t, vertex.t_in);
            vertex.t_out = self.base_vector_from_transformed(t, vertex.t_out);
        }
        path
    }
    pub fn is_animated(&self) -> bool {
        MASK_PARAMS.iter().any(|p| self.param(p).is_some_and(Param::is_animated))
    }
    /// Keyframe times of every mask parameter (for the keyframe lane / presets).
    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut params = vec![&mut self.path, &mut self.feather, &mut self.opacity, &mut self.expansion];
        if let Some(position) = &mut self.position_param {
            params.push(position);
        }
        if let Some(size) = &mut self.size_param {
            params.push(size);
        }
        if let Some(anchor) = &mut self.anchor_param {
            params.push(anchor);
        }
        if let Some(base) = &mut self.roundness_base {
            params.push(base);
        }
        params
    }
}

fn path_bounds(path: &MaskPath) -> (Vec2, f64, f64) {
    let points = path.flatten(0.5);
    if points.is_empty() {
        return (Vec2::ZERO, 0.0, 0.0);
    }
    let min_x = points.iter().map(|point| point.x).fold(f64::INFINITY, f64::min);
    let max_x = points.iter().map(|point| point.x).fold(f64::NEG_INFINITY, f64::max);
    let min_y = points.iter().map(|point| point.y).fold(f64::INFINITY, f64::min);
    let max_y = points.iter().map(|point| point.y).fold(f64::NEG_INFINITY, f64::max);
    (Vec2::new((min_x + max_x) * 0.5, (min_y + max_y) * 0.5), max_x - min_x, max_y - min_y)
}

/// Parameter schemas of the mask rows in Effect Controls (and the MCP schema).
pub fn mask_param_defs() -> &'static [ParamDef] {
    use std::sync::OnceLock;
    static DEFS: OnceLock<Vec<ParamDef>> = OnceLock::new();
    DEFS.get_or_init(|| {
        let fl = |id, label, def, (min, max): (f64, f64), (smin, smax): (f64, f64), unit| ParamDef {
            id,
            label,
            kind: ParamKind::Float { min, max, soft_min: smin, soft_max: smax, unit, decimals: 1 },
            default: ParamValue::Float(def),
            animatable: true,
            group: None,
        };
        vec![
            ParamDef { id: "path", label: "Mask Path", kind: ParamKind::Path, default: ParamValue::Path(MaskPath::default()), animatable: true, group: None },
            ParamDef { id: "position", label: "Position", kind: ParamKind::Point, default: ParamValue::Vec2(Vec2::ZERO), animatable: true, group: None },
            ParamDef { id: "size", label: "Size", kind: ParamKind::Point, default: ParamValue::Vec2(Vec2::new(1.0, 1.0)), animatable: true, group: None },
            ParamDef { id: "anchor", label: "Anchor Point", kind: ParamKind::Point, default: ParamValue::Vec2(Vec2::ZERO), animatable: true, group: None },
            fl("feather", "Mask Feather", 10.0, (0.0, 10_000.0), (0.0, 500.0), ""),
            fl("opacity", "Mask Opacity", 100.0, (0.0, 100.0), (0.0, 100.0), " %"),
            fl("expansion", "Mask Expansion", 0.0, (-10_000.0, 10_000.0), (-500.0, 500.0), ""),
        ]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use filmcraft_time::Tick;

    #[test]
    fn resizing_a_scaled_mask_keeps_the_opposite_edge_and_custom_anchor() {
        let t = Tick::ZERO;
        let path = MaskPath::rect(0.0, 0.0, 100.0, 100.0);
        let mut m = Mask::new("Box", path.clone());
        m.anchor = Some(Vec2::new(25.0, 50.0));
        m.size_param = Some(Param::new(ParamValue::Vec2(Vec2::new(200.0, 100.0))));
        let (pos, size) = m.resized_geometry_at(t, Vec2::new(1.0, 0.0), Vec2::new(100.0, 42.0)).unwrap();
        assert_eq!(size, Vec2::new(300.0, 100.0));
        m.position_param = Some(Param::new(ParamValue::Vec2(pos)));
        m.size_param = Some(Param::new(ParamValue::Vec2(size)));
        assert_eq!(path_bounds(&m.transformed_path_at(t)), (Vec2::new(125.0, 50.0), 300.0, 100.0));
        assert_eq!(m.path_at(t), path);
        assert!(m.resized_geometry_at(t, Vec2::new(1.0, 0.0), Vec2::new(f64::NAN, 0.0)).is_none());
    }

    /// A mask's colour range (schema v20) is kept as read and written back unchanged, not dropped on save.
    #[test]
    fn a_masks_colour_range_survives_a_round_trip() {
        let range = serde_json::json!({"hue": [0.1, 0.2], "luma": [0.0, 0.2], "softness": 5});
        let mut value = serde_json::to_value(Mask::new("Mask (1)", MaskPath::ellipse(Vec2::new(10.0, 10.0), Vec2::new(5.0, 5.0)))).unwrap();
        assert!(value.get("color").is_none(), "a mask without a range writes none");
        value["color"] = range.clone();
        let mask: Mask = serde_json::from_value(value).unwrap();
        assert_eq!(serde_json::to_value(&mask).unwrap()["color"], range);
    }

    #[test]
    fn ellipse_flattens_onto_the_ellipse() {
        let p = MaskPath::ellipse(Vec2::new(100.0, 50.0), Vec2::new(40.0, 20.0));
        let pts = p.flatten(0.05);
        assert!(pts.len() > 16, "{}", pts.len());
        for q in &pts {
            let e = ((q.x - 100.0) / 40.0).powi(2) + ((q.y - 50.0) / 20.0).powi(2);
            assert!((e - 1.0).abs() < 0.01, "{q:?} off the ellipse: {e}");
        }
    }

    #[test]
    fn polygon_flattens_to_its_corners() {
        let p = MaskPath::rect(0.0, 0.0, 10.0, 5.0);
        assert_eq!(p.flatten(0.1), vec![Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), Vec2::new(10.0, 5.0), Vec2::new(0.0, 5.0)]);
    }

    #[test]
    fn path_keyframes_interpolate_vertexwise() {
        let a = MaskPath::rect(0.0, 0.0, 10.0, 10.0);
        let b = a.transformed(&Affine::translate(100.0, 20.0));
        let mut m = Mask::new("Mask (1)", a.clone());
        m.path.put_keyframe(Tick(0), ParamValue::Path(a));
        m.path.put_keyframe(Tick(100), ParamValue::Path(b));
        let mid = m.path_at(Tick(50));
        assert_eq!(mid.vertices[0].p, Vec2::new(50.0, 10.0));
        assert_eq!(mid.vertices[2].p, Vec2::new(60.0, 20.0));
        // different vertex counts hold the earlier path
        m.path.put_keyframe(Tick(200), ParamValue::Path(MaskPath::ellipse(Vec2::ZERO, Vec2::new(1.0, 1.0))));
        m.path.put_keyframe(Tick(300), ParamValue::Path(MaskPath::polygon(&[Vec2::ZERO, Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)])));
        assert_eq!(m.path_at(Tick(250)).len(), 4);
    }

    #[test]
    fn modes_combine() {
        assert_eq!(MaskMode::Add.combine(0.0, 0.5), 0.5);
        assert_eq!(MaskMode::Subtract.combine(1.0, 0.25), 0.75);
        assert_eq!(MaskMode::Intersect.combine(0.5, 0.5), 0.25);
        assert_eq!(MaskMode::Difference.combine(1.0, 1.0), 0.0);
        assert_eq!(MaskMode::from_name("intersect"), Some(MaskMode::Intersect));
        assert_eq!(TrackMethod::from_name("Position & Rotation"), Some(TrackMethod::PositionRotation));
    }

    #[test]
    fn mask_serde_round_trip() {
        let mut m = Mask::new("Mask (1)", MaskPath::ellipse(Vec2::new(5.0, 5.0), Vec2::new(3.0, 2.0)));
        m.inverted = true;
        m.mode = MaskMode::Subtract;
        m.feather.put_keyframe(Tick(10), ParamValue::Float(4.0));
        let s = serde_json::to_string(&m).unwrap();
        let back: Mask = serde_json::from_str(&s).unwrap();
        assert_eq!(back, m);
    }

    #[test]
    fn rounded_rect_corners_are_quarter_circles() {
        let p = MaskPath::rounded_rect(0.0, 0.0, 100.0, 60.0, 20.0);
        assert_eq!(p.len(), 8);
        // top-left corner: a quarter circle of radius 20 about (20, 20); the edges stay straight
        let pts = p.flatten(0.01);
        let mut on_arc = 0;
        for q in &pts {
            let (cx, cy) = (q.x.clamp(20.0, 80.0), q.y.clamp(20.0, 40.0));
            let d = ((q.x - cx).powi(2) + (q.y - cy).powi(2)).sqrt();
            if (q.x - cx).abs() > 1e-9 && (q.y - cy).abs() > 1e-9 {
                on_arc += 1;
                assert!((d - 20.0).abs() < 0.03, "{q:?} is {d} from its corner centre");
            }
            assert!(q.x >= -1e-9 && q.x <= 100.0 + 1e-9 && q.y >= -1e-9 && q.y <= 60.0 + 1e-9, "{q:?} outside the rectangle");
        }
        assert!(on_arc >= 8, "the corners are curved: {on_arc} arc points");
        // the sharp corner itself is cut away
        assert!(pts.iter().all(|q| q.x + q.y > 5.0), "the corner at (0, 0) is rounded off");
        // radius 0 is the plain rectangle
        assert_eq!(MaskPath::rounded_rect(0.0, 0.0, 10.0, 5.0, 0.0), MaskPath::rect(0.0, 0.0, 10.0, 5.0));
    }

    #[test]
    fn rounding_clamps_to_half_an_edge_and_ignores_curves_and_hostile_input() {
        // a radius larger than the shape gives a stadium: fillets meet at the edges' midpoints
        let p = MaskPath::rounded_rect(0.0, 0.0, 100.0, 40.0, 1e9);
        assert_eq!(p.len(), 8);
        for v in &p.vertices {
            assert!(v.p.x.is_finite() && v.p.y.is_finite());
        }
        assert!(p.vertices.iter().any(|v| (v.p - Vec2::new(0.0, 20.0)).length() < 1e-9), "{:?}", p.vertices);
        // a triangle: the 60° turns get fillets tangent to both edges, within the triangle
        let tri = MaskPath::polygon(&[Vec2::new(0.0, 0.0), Vec2::new(100.0, 0.0), Vec2::new(50.0, 86.6)]);
        let r = tri.with_rounded_corners(10.0, &tri.roundable_corners());
        assert_eq!(r.len(), 6);
        assert!(r.vertices.iter().all(|v| v.p.y >= -1e-9));
        // an ellipse has no sharp corners; NaN / negative radii and bad indices change nothing harmful
        let e = MaskPath::ellipse(Vec2::new(50.0, 50.0), Vec2::new(30.0, 20.0));
        assert!(e.roundable_corners().is_empty());
        assert_eq!(e.with_rounded_corners(10.0, &[0, 1, 2, 3]), e);
        let sq = MaskPath::rect(0.0, 0.0, 10.0, 10.0);
        assert_eq!(sq.with_rounded_corners(5.0, &[usize::MAX, 99]), sq);
        for bad in [f64::NAN, f64::INFINITY, -3.0, 0.0] {
            let q = sq.with_rounded_corners(bad, &[0]);
            assert_eq!(q.len(), 5, "a listed corner always splits in two");
            assert!(q.vertices.iter().all(|v| v.is_corner() && v.p.x.is_finite()));
        }
        // a collinear vertex splits into two coincident corners, keeping vertex counts stable
        let line = MaskPath::polygon(&[Vec2::new(0.0, 0.0), Vec2::new(5.0, 0.0), Vec2::new(10.0, 0.0), Vec2::new(5.0, 5.0)]);
        let q = line.with_rounded_corners(2.0, &[1]);
        assert_eq!(q.len(), 5);
        assert_eq!(q.vertices[1].p, q.vertices[2].p);
    }
}
