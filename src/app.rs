use std::sync::Arc;
use winit::{
    application::ApplicationHandler,
    event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::ActiveEventLoop,
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};
use crate::camera::Camera;
use crate::gpu::WgpuState;

pub struct App {
    pub window: Option<Arc<Window>>,
    pub wgpu_state: Option<WgpuState>,
    pub camera: Camera,
    pub mouse_pressed: bool,
    pub last_mouse_pos: Option<(f64, f64)>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() { return; }

        let window = Arc::new(
            event_loop.create_window(
                Window::default_attributes()
                    .with_title("Astrea — LOD0")
                    .with_inner_size(winit::dpi::LogicalSize::new(1000, 800)),
            ).unwrap(),
        );
        self.window = Some(window.clone());

        let size = window.inner_size();
        self.camera.update_aspect(size.width, size.height);

        self.wgpu_state = Some(WgpuState::new(&window, &self.camera));
        window.request_redraw();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),

            WindowEvent::Resized(size) => {
                self.camera.update_aspect(size.width, size.height);
                if let Some(state) = &mut self.wgpu_state {
                    state.resize(size.width, size.height);
                    state.update_camera(&self.camera);
                }
            }

            // Вращение — зажатое колесо мыши (Middle)
            WindowEvent::MouseInput { state, button, .. } => {
                if button == MouseButton::Middle {
                    self.mouse_pressed = state == ElementState::Pressed;
                    if !self.mouse_pressed { self.last_mouse_pos = None; }
                }
            }

            WindowEvent::CursorMoved { position, .. } => {
                if self.mouse_pressed {
                    if let Some((lx, ly)) = self.last_mouse_pos {
                        let dx = (position.x - lx) as f32;
                        let dy = (position.y - ly) as f32;
                        self.camera.process_mouse(dx, -dy);
                        if let Some(s) = &self.wgpu_state { s.update_camera(&self.camera); }
                    }
                    self.last_mouse_pos = Some((position.x, position.y));
                }
            }

            WindowEvent::MouseWheel { delta, .. } => {
                let d = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 60.0,
                };
                self.camera.zoom(d);
                if let Some(s) = &self.wgpu_state { s.update_camera(&self.camera); }
            }

            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed {
                    if let PhysicalKey::Code(code) = event.physical_key {
                        let dbg = match code {
                            KeyCode::Digit0 => Some(0u32),
                            KeyCode::Digit1 => Some(1),
                            KeyCode::Digit2 => Some(2),
                            KeyCode::Digit3 => Some(3),
                            KeyCode::Digit4 => Some(4),
                            KeyCode::Digit5 => Some(5),
                            KeyCode::Digit6 => Some(6),
                            _ => None,
                        };
                        if let Some(state) = &mut self.wgpu_state {
                            match code {
                                KeyCode::KeyC => { state.show_clouds = !state.show_clouds; }
                                KeyCode::KeyA => { state.show_atmo = !state.show_atmo; }
                                _ => {}
                            }
                        }
                        if let (Some(d), Some(state)) = (dbg, &mut self.wgpu_state) {
                            state.recompute(d);
                            state.update_camera(&self.camera);
                        }
                    }
                }
            }

            WindowEvent::RedrawRequested => {
                if let Some(state) = &mut self.wgpu_state {
                    state.update_camera(&self.camera);
                    state.render();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}