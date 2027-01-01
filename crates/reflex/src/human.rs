//! Человек: кости по пропорциям Curio (`figure.rig.Build`), массы и моменты инерции звеньев по de Leva (1996),
//! пределы суставов и силы мышц взрослого. Поза покоя — стоит прямо, руки вдоль тела, все повороты нулевые.

use crate::body::*;
use crate::math::*;
use crate::shape::Shape;
use crate::world::Geom;

pub const PELVIS: usize = 0;
pub const SPINE: usize = 1;
pub const CHEST: usize = 2;
pub const NECK: usize = 3;
pub const HEAD: usize = 4;
/// Правая сторона — 0, левая — 1.
pub const SHOULDER: [usize; 2] = [5, 8];
pub const ELBOW: [usize; 2] = [6, 9];
pub const WRIST: [usize; 2] = [7, 10];
pub const HIP: [usize; 2] = [11, 15];
pub const KNEE: [usize; 2] = [12, 16];
pub const ANKLE: [usize; 2] = [13, 17];
pub const TOE: [usize; 2] = [14, 18];
pub const LINKS: usize = 19;
/// Знак стороны по оси x.
pub const SIDE: [f64; 2] = [1.0, -1.0];

pub const NAMES: [&str; LINKS] = [
    "pelvis", "spine", "chest", "neck", "head", "shoulder.r", "elbow.r", "wrist.r", "shoulder.l", "elbow.l", "wrist.l", "hip.r", "knee.r", "ankle.r",
    "toe.r", "hip.l", "knee.l", "ankle.l", "toe.l",
];

/// Телосложение: те же числа, что у `Build` в Curio, только рост в метрах, и ещё масса.
#[derive(Copy, Clone, Debug)]
pub struct Build {
    pub height: f64,
    pub mass: f64,
    pub heads: f64,
    pub legs: f64,
    pub shoulders: f64,
    pub hips: f64,
    pub hand: f64,
    pub foot: f64,
    pub arms: f64,
    pub neck: f64,
    pub girth: f64,
    /// Сила мышц относительно обычного взрослого.
    pub power: f64,
}

pub const MAN: Build =
    Build { height: 1.76, mass: 76.0, heads: 7.5, legs: 0.51, shoulders: 0.105, hips: 0.052, hand: 0.108, foot: 0.152, arms: 1.0, neck: 1.0, girth: 1.0, power: 1.0 };
pub const WOMAN: Build =
    Build { height: 1.64, mass: 60.0, heads: 7.3, legs: 0.505, shoulders: 0.092, hips: 0.058, hand: 0.106, foot: 0.148, girth: 0.97, power: 0.85, ..MAN };
pub const TEEN: Build = Build { height: 1.71, mass: 60.0, heads: 7.1, shoulders: 0.101, hips: 0.05, hand: 0.109, foot: 0.153, girth: 0.9, power: 0.9, ..MAN };

/// Размеры, нужные рефлексам.
#[derive(Copy, Clone, Debug)]
pub struct Human {
    pub build: Build,
    pub thigh: f64,
    pub shin: f64,
    /// Высота голеностопа над подошвой.
    pub sole: f64,
    pub foot: f64,
    pub upper: f64,
    pub fore: f64,
    pub hand: f64,
    pub hip: f64,
    pub shoulder: f64,
    /// Высота центра масс стоящего тела над полом.
    pub com: f64,
}

const DEG: f64 = std::f64::consts::PI / 180.0;

impl Human {
    pub fn leg(&self) -> f64 {
        self.thigh + self.shin
    }
    pub fn arm(&self) -> f64 {
        self.upper + self.fore
    }
    /// Углы подошвы в осях стопы: пятка и плюсна, внутренний и внешний край. side — сторона тела.
    pub fn sole_points(&self, side: usize) -> [V3; 4] {
        let (f, s, z) = (self.foot, SIDE[side], -self.sole);
        [v3(-s * 0.08 * f, -0.19 * f, z), v3(s * 0.09 * f, -0.19 * f, z), v3(-s * 0.12 * f, 0.50 * f, z), v3(s * 0.14 * f, 0.42 * f, z)]
    }
}

impl Human {
    /// Кончики пальцев ноги в осях пальцев: последние сантиметры опоры держат они.
    pub fn toe_points(&self, side: usize) -> [V3; 2] {
        let (f, s, h) = (self.foot, SIDE[side], self.build.height);
        [v3(-s * 0.12 * f - s * 0.012 * h, 0.14 * f, -0.013 * h), v3(s * 0.13 * f - s * 0.012 * h, 0.05 * f, -0.013 * h)]
    }
}

/// Тело, формы для касаний и размеры.
pub fn human(b: Build) -> (Body, Vec<Geom>, Human) {
    let h = b.height;
    let hh = h / b.heads;
    let hip_z = b.legs * h;
    let sh_z = h - 1.47 * hh;
    let head_z = h - 0.7 * hh;
    let neck_z = head_z - 0.5 * hh * b.neck;
    let chest_z = h - 2.18 * hh;
    let spine_z = hip_z + 0.45 * (chest_z - hip_z);
    let child = ((b.heads - 5.5) / 2.0).clamp(0.0, 1.0);
    let arm_k = (0.93 + 0.07 * child) * b.arms;
    let (upper, fore, hand) = (0.186 * h * arm_k, 0.146 * h * arm_k, b.hand * h);
    let sole = 0.039 * h;
    let thigh = 0.5 * (hip_z - sole);
    let (sw, hw, foot) = (b.shoulders * h, b.hips * h, b.foot * h);
    let g = b.girth;

    let mut links: Vec<Link> = vec![];
    // Радиусы инерции — доли длины звена: вокруг x (вперёд-назад), y (вбок), z (вдоль).
    let mut add = |name, parent, joint, anchor: V3, com: V3, share: f64, len: f64, gyr: V3, range, (power, back): (V3, V3), (tone, drag): (f64, f64)| {
        let m = b.mass * share;
        let inertia = v3((gyr.x * len).powi(2), (gyr.y * len).powi(2), (gyr.z * len).powi(2)) * m;
        // Силы мышц растут с массой и ростом.
        let k = b.power * b.mass * h / (76.0 * 1.76);
        links.push(Link { name, parent, joint, anchor, com, mass: m, inertia, range, power: power * k, back: back * k, tone: tone * k, drag: drag * k, dof: 0, n: 0 });
    };
    // Моменты: в плюс и в минус по осям ребёнка. Ось x: бедро и голеностоп в плюс сгибаются, спина и шея
    // в плюс разгибаются. Колено — петля вокруг −x: плюс сгибает, минус разгибает.
    let both = |p: V3| (p, p);
    let cone = |cx: f64, cy: f64, x: f64, y: f64, t0: f64, t1: f64| Range::Cone {
        center: Q::about(X, cx * DEG).mul(Q::about(Y, cy * DEG)),
        swing: [x * DEG, y * DEG],
        twist: [t0 * DEG, t1 * DEG],
    };
    add("pelvis", None, Joint::Free, ZERO, v3(0.0, -0.005 * h, 0.1 * (spine_z - hip_z)), 0.1117, 0.1457 / 1.741 * h, v3(0.551, 0.615, 0.587), Range::None, both(ZERO), (0.0, 0.0));
    add(
        "spine", Some(PELVIS), Joint::Ball, v3(0.0, -0.04 * hh, spine_z - hip_z), v3(0.0, 0.02 * hh, 0.42 * (chest_z - spine_z)), 0.1633, 0.2155 / 1.741 * h,
        v3(0.383, 0.482, 0.468), cone(-13.0, 0.0, 34.0, 24.0, -22.0, 22.0), both(v3(240.0, 190.0, 110.0)), (250.0, 3.0),
    );
    add(
        "chest", Some(SPINE), Joint::Ball, v3(0.0, -0.02 * hh, chest_z - spine_z), v3(0.0, 0.03 * hh, 0.48 * (neck_z - chest_z)), 0.1596, 0.1707 / 1.741 * h,
        v3(0.454, 0.716, 0.659), cone(-9.0, 0.0, 28.0, 20.0, -32.0, 32.0), both(v3(200.0, 170.0, 100.0)), (250.0, 3.0),
    );
    add(
        "neck", Some(CHEST), Joint::Ball, v3(0.0, -0.06 * hh, neck_z - chest_z), v3(0.0, 0.02 * hh, 0.5 * (head_z - neck_z)), 0.0144, 0.10 / 1.741 * h,
        v3(0.5, 0.5, 0.45), cone(-3.0, 0.0, 38.0, 30.0, -45.0, 45.0), (v3(45.0, 35.0, 20.0), v3(28.0, 35.0, 20.0)), (30.0, 0.6),
    );
    add(
        "head", Some(NECK), Joint::Ball, v3(0.0, 0.07 * hh, head_z - neck_z), v3(0.0, 0.03 * hh, 0.18 * hh), 0.055, 0.2033 / 1.741 * h,
        v3(0.376, 0.362, 0.312), cone(0.0, 0.0, 26.0, 18.0, -32.0, 32.0), (v3(35.0, 28.0, 16.0), v3(22.0, 28.0, 16.0)), (22.0, 0.4),
    );
    for s in 0..2 {
        let (k, r) = (SIDE[s], s == 0);
        let chest = v3(k * sw, 0.0, sh_z - chest_z);
        let n = |a, b| if r { a } else { b };
        add(
            n("shoulder.r", "shoulder.l"), Some(CHEST), Joint::Ball, chest, v3(0.0, 0.0, -0.577 * upper), 0.0271, upper, v3(0.285, 0.269, 0.158),
            cone(58.0, -k * 42.0, 104.0, 96.0, -85.0, 85.0), both(v3(95.0, 90.0, 55.0)), (40.0, 0.5),
        );
        add(
            n("elbow.r", "elbow.l"), Some(SHOULDER[s]), Joint::Hinge(X), v3(0.0, 0.0, -upper), v3(0.0, 0.0, -0.457 * fore), 0.0162, fore,
            v3(0.276, 0.265, 0.121), Range::Turn([2.0 * DEG, 145.0 * DEG]), (X * 75.0, X * 60.0), (28.0, 0.25),
        );
        add(
            n("wrist.r", "wrist.l"), Some(ELBOW[s]), Joint::Ball, v3(0.0, 0.0, -fore), v3(0.0, 0.0, -0.36 * hand), 0.0061, 0.0862 / 1.741 * h * 1.3,
            v3(0.5, 0.45, 0.35), cone(0.0, 0.0, 28.0, 68.0, -80.0, 80.0), both(v3(14.0, 14.0, 10.0)), (12.0, 0.08),
        );
    }
    for s in 0..2 {
        let (k, r) = (SIDE[s], s == 0);
        let n = |a, b| if r { a } else { b };
        add(
            n("hip.r", "hip.l"), Some(PELVIS), Joint::Ball, v3(k * hw, 0.0, 0.0), v3(0.0, 0.0, -0.41 * thigh), 0.1416, thigh, v3(0.329, 0.329, 0.149),
            cone(50.0, -k * 12.0, 74.0, 40.0, -42.0, 42.0), (v3(160.0, 150.0, 80.0), v3(240.0, 150.0, 80.0)), (120.0, 1.5),
        );
        add(
            n("knee.r", "knee.l"), Some(HIP[s]), Joint::Hinge(-X), v3(0.0, 0.0, -thigh), v3(0.0, 0.0, -0.446 * thigh), 0.0433, thigh,
            v3(0.255, 0.249, 0.103), Range::Turn([1.0 * DEG, 150.0 * DEG]), (X * 100.0, X * 200.0), (80.0, 0.8),
        );
        add(
            n("ankle.r", "ankle.l"), Some(KNEE[s]), Joint::Ball, v3(0.0, 0.0, -thigh), v3(0.0, 0.14 * foot, -0.55 * sole), 0.0117, foot,
            v3(0.257, 0.124, 0.245), cone(-10.0, 0.0, 36.0, 20.0, -9.0, 9.0), (v3(50.0, 40.0, 30.0), v3(180.0, 40.0, 30.0)), (190.0, 0.6),
        );
        add(
            n("toe.r", "toe.l"), Some(ANKLE[s]), Joint::Hinge(X), v3(k * 0.012 * h, 0.48 * foot, 0.013 * h - sole), v3(0.0, 0.09 * foot, 0.0), 0.0020,
            0.25 * foot, v3(0.35, 0.35, 0.35), Range::Turn([-25.0 * DEG, 60.0 * DEG]), both(X * 25.0), (20.0, 0.08),
        );
    }

    // Группы: торс 1, голова 2, руки 4 и 8, бёдра 16 и 32, голени со стопами 64 и 128.
    let mut geoms = vec![];
    let mut cap = |link, a: V3, b: V3, ra: f64, rb: f64, mu, group, hits| geoms.push(Geom { link, shape: Shape::Capsule { a, b, ra, rb }, mu, group, hits });
    cap(PELVIS, v3(-0.42 * hw - 0.02, -0.01, 0.02), v3(0.42 * hw + 0.02, -0.01, 0.02), 0.108 * g, 0.108 * g, 0.55, 1, 4 | 8);
    cap(SPINE, v3(-0.035, 0.005, 0.03), v3(0.035, 0.005, 0.03), 0.105 * g, 0.105 * g, 0.55, 1, 4 | 8 | 16 | 32);
    cap(CHEST, v3(-0.055, 0.0, 0.04), v3(0.055, 0.0, 0.04), 0.112 * g, 0.112 * g, 0.55, 1, 4 | 8 | 16 | 32);
    cap(CHEST, v3(-0.62 * sw, -0.015, 0.155), v3(0.62 * sw, -0.015, 0.155), 0.082 * g, 0.082 * g, 0.55, 1, 4 | 8);
    cap(HEAD, v3(0.0, 0.012, 0.0), v3(0.0, 0.018, 0.085), 0.080, 0.096, 0.5, 2, 4 | 8 | 16 | 32);
    for s in 0..2 {
        let (arm, other) = ([4, 8][s], [8, 4][s]);
        let k = SIDE[s];
        cap(SHOULDER[s], ZERO, v3(0.0, 0.0, -0.30 * upper), 0.056 * g, 0.050 * g, 0.55, 0, 0);
        cap(SHOULDER[s], v3(0.0, 0.0, -0.45 * upper), v3(0.0, 0.0, -upper), 0.046 * g, 0.041 * g, 0.55, arm, 1 | other);
        cap(ELBOW[s], ZERO, v3(0.0, 0.0, -fore), 0.041 * g, 0.027 * g, 0.6, arm, 1 | 2 | other | 16 | 32);
        cap(WRIST[s], v3(0.0, 0.0, -0.25 * hand), v3(0.0, 0.0, -0.72 * hand), 0.030, 0.022, 0.9, arm, 1 | 2 | other | 16 | 32);
        let (th, oth, sh, osh) = ([16, 32][s], [32, 16][s], [64, 128][s], [128, 64][s]);
        cap(HIP[s], v3(0.0, 0.0, -0.05), v3(0.0, 0.0, -thigh), 0.078 * g, 0.054 * g, 0.55, th, 1 | 2 | 4 | 8 | oth);
        cap(KNEE[s], ZERO, v3(0.0, -0.005, -0.94 * thigh), 0.053 * g, 0.036 * g, 0.6, sh, osh);
        let r = 0.022;
        let z = r - sole;
        cap(ANKLE[s], v3(-k * 0.035 * foot, -0.15 * foot, z), v3(k * 0.045 * foot, -0.15 * foot, z), r, r, 1.0, sh, osh);
        cap(ANKLE[s], v3(-k * 0.06 * foot, 0.44 * foot, z), v3(k * 0.09 * foot, 0.36 * foot, z), r, r, 1.0, sh, osh);
        let tz = 0.016 - 0.013 * h;
        cap(TOE[s], v3(-k * 0.10 * foot, 0.16 * foot, tz), v3(k * 0.02 * foot, 0.12 * foot, tz), 0.016, 0.016, 1.0, sh, osh);
    }
    let mut body = Body::new(links);
    body.pos = v3(0.0, 0.0, hip_z);
    body.place();
    let com = body.com().z;
    (body, geoms, Human { build: b, thigh, shin: thigh, sole, foot, upper, fore, hand, hip: hw, shoulder: sw, com })
}

/// Нога: бедро, колено, голеностоп. Возвращает поворот бедра в тазу, сгиб колена, поворот стопы в голени и недолёт.
pub fn leg_ik(h: &Human, hip: V3, pelvis: Q, ankle: V3, foot: Q, toward: V3) -> (Q, f64, Q, f64) {
    let d = ankle - hip;
    let (a, b) = (h.thigh, h.shin);
    let l = d.len().clamp(0.25, (a + b) * 0.9985);
    let up = -d.unit_or(-Z);
    let x = toward.cross(up).unit_or(pelvis.rot(X));
    let leg = Q::from_mat(&M3::from_cols(x, up.cross(x), up));
    let bend = std::f64::consts::PI - ((a * a + b * b - l * l) / (2.0 * a * b)).clamp(-1.0, 1.0).acos();
    let lift = ((a * a + l * l - b * b) / (2.0 * a * l)).clamp(-1.0, 1.0).acos();
    let thigh = leg.mul(Q::about(X, lift));
    let shin = thigh.mul(Q::about(X, -bend));
    (pelvis.conj().mul(thigh), bend, shin.conj().mul(foot), (d.len() - l).max(0.0))
}

/// Рука: запястье в точку wrist, локоть смотрит в сторону pole. Поворот плеча в груди и сгиб локтя.
pub fn arm_ik(h: &Human, shoulder: V3, chest: Q, wrist: V3, pole: V3) -> (Q, f64) {
    let d = wrist - shoulder;
    let (a, b) = (h.upper, h.fore);
    let l = d.len().clamp(0.12, (a + b) * 0.995);
    let up = -d.unit_or(-Z);
    let x = (-pole).cross(up).unit_or(chest.rot(X));
    let arm = Q::from_mat(&M3::from_cols(x, up.cross(x), up));
    let bend = std::f64::consts::PI - ((a * a + b * b - l * l) / (2.0 * a * b)).clamp(-1.0, 1.0).acos();
    let back = ((a * a + l * l - b * b) / (2.0 * a * l)).clamp(-1.0, 1.0).acos();
    (chest.conj().mul(arm.mul(Q::about(X, -back))), bend)
}
