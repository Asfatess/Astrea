use glam::{Mat4, Vec3};

pub struct Camera {
    pub distance: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub aspect: f32,
    pub fov: f32,
    pub znear: f32,
    pub zfar: f32,
}

impl Camera {
    /// LOD-фактор каскада (из документации, раздел 2).
    pub const LOD_K: f32 = 1.934;
    /// Опорное расстояние: на нём чувствительность равна BASE_SENS.
    const REF_DIST: f32 = 3.0;
    const BASE_SENS: f32 = 0.0055;

    pub fn new(aspect: f32) -> Self {
        Self {
            distance: 3.0,
            yaw: 0.0,
            pitch: 0.0,
            aspect,
            fov: f32::to_radians(45.0),
            znear: 0.01,
            zfar: 100.0,
        }
    }

    pub fn update_aspect(&mut self, width: u32, height: u32) {
        if height > 0 {
            self.aspect = width as f32 / height as f32;
        }
    }

    /// Сколько LOD-шагов пройдено от опорного масштаба (может быть нецелым).
    pub fn lod_steps(&self) -> f32 {
        (Self::REF_DIST / self.distance.max(0.02)).ln() / Self::LOD_K.ln()
    }

    /// Орбита (средняя кнопка мыши).
    /// Скорость падает в LOD_K раз за каждый пройденный LOD-шаг:
    /// чем ближе к поверхности, тем точнее наведение.
    pub fn process_mouse(&mut self, dx: f32, dy: f32) {
        let sens = Self::BASE_SENS * Self::LOD_K.powf(-self.lod_steps());
        self.yaw -= dx * sens;

        let lim = f32::to_radians(89.0);
        self.pitch = (self.pitch - dy * sens).clamp(-lim, lim);
    }

    /// Зум колесом. delta > 0 — приближение.
    pub fn zoom(&mut self, delta: f32) {
        let f = (-delta * 0.22).exp();
        self.distance = (self.distance * f).clamp(1.02, 20.0);
    }

    pub fn position(&self) -> Vec3 {
        Vec3::new(
            self.distance * self.pitch.cos() * self.yaw.sin(),
            self.distance * self.pitch.sin(),
            self.distance * self.pitch.cos() * self.yaw.cos(),
        )
    }

    pub fn view_proj(&self) -> Mat4 {
        let view = Mat4::look_at_rh(self.position(), Vec3::ZERO, Vec3::Y);
        let proj = Mat4::perspective_rh(self.fov, self.aspect, self.znear, self.zfar);
        proj * view
    }
}