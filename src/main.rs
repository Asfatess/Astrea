mod app;
mod camera;
mod gpu;
mod math;
mod terrain;

use winit::event_loop::EventLoop;
use crate::app::App;
use crate::camera::Camera;

fn main() {
    env_logger::init();
    let event_loop = EventLoop::new().unwrap();

    let mut app = App {
        window: None,
        wgpu_state: None,
        camera: Camera::new(800.0 / 600.0),
        mouse_pressed: false,
        last_mouse_pos: None,
    };

    event_loop.run_app(&mut app).unwrap();
}