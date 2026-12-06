use std::sync::Arc;
use wgpu::util::DeviceExt;
use bytemuck::{Pod, Zeroable};
use winit::window::Window;
use crate::camera::Camera;
use crate::terrain::{generate_cubesphere_geometry, Vertex};
use crate::terrain::plates::{generate_plates, PlateGpu};

const TEX_SIZE: u32 = 1024;
const MESH_RES: u32 = 160;
/// Разрешение грани поля облаков
const CLOUD_N: u32 = 512;
/// Разрешение оболочки облаков/атмосферы
const SHELL_RES: u32 = 24;
const SEED:     u32 = 12345;
const SUN_DIR:  [f32; 4] = [0.62, 0.30, 0.72, 0.0];

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct CameraUniform {
    view_proj:  [[f32; 4]; 4],
    camera_pos: [f32; 4],
    sun_dir:    [f32; 4],
    flags:      [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct TerrainParams {
    seed:       u32,
    resolution: u32,
    face_id:    u32,
    debug:      u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct CloudParams {
    time:       f32,
    resolution: u32,
    face_id:    u32,
    seed:       u32,
}

pub struct WgpuState {
    pub surface: wgpu::Surface<'static>,
    pub device:  wgpu::Device,
    pub queue:   wgpu::Queue,
    pub config:  wgpu::SurfaceConfiguration,
    pub render_pipeline:  wgpu::RenderPipeline,
    pub cloud_pipeline:   wgpu::RenderPipeline,
    pub atmo_pipeline:    wgpu::RenderPipeline,
    pub compute_pipeline: wgpu::ComputePipeline,
    pub cloud_compute_pipeline: wgpu::ComputePipeline,

    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer:  wgpu::Buffer,
    pub num_indices:   u32,
    pub shell_vb: wgpu::Buffer,
    pub shell_ib: wgpu::Buffer,
    pub shell_indices: u32,

    pub camera_buffer:     wgpu::Buffer,
    pub camera_bind_group: wgpu::BindGroup,

    pub height_textures:       Vec<wgpu::Texture>,
    pub height_texture_views:  Vec<wgpu::TextureView>,
    pub compute_bind_groups:   Vec<wgpu::BindGroup>,
    pub render_tex_bind_group: wgpu::BindGroup,

    pub cloud_textures:      Vec<wgpu::Texture>,
    pub cloud_views:         Vec<wgpu::TextureView>,
    pub cloud_bind_groups:   Vec<wgpu::BindGroup>,
    pub cloud_params:        Vec<wgpu::Buffer>,
    pub cloud_render_bind_group: wgpu::BindGroup,

    pub depth_texture:      wgpu::Texture,
    pub depth_texture_view: wgpu::TextureView,

    pub params_buffers: Vec<wgpu::Buffer>,
    pub _plates_buffer: wgpu::Buffer,
    pub debug:          u32,
    pub show_clouds:    bool,
    pub show_atmo:      bool,
    pub time:           f32,
}

impl WgpuState {
    pub fn new(window: &Arc<Window>, camera: &Camera) -> Self {
        let instance = wgpu::Instance::default();
        let surface  = instance.create_surface(window.clone()).unwrap();

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        })).expect("Нет GPU адаптера");

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("Astrea Device"),
                required_features: wgpu::Features::TEXTURE_BINDING_ARRAY
                    | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
                required_limits: wgpu::Limits::default(),
            },
            None,
        )).expect("Нет устройства");

        let size = window.inner_size();
        let config = surface.get_default_config(&adapter, size.width, size.height).unwrap();
        surface.configure(&device, &config);

        // ---------------- плиты ----------------
        let plates: Vec<PlateGpu> = generate_plates(SEED as u64);
        let plates_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Plates Buffer"),
            contents: bytemuck::cast_slice(&plates),
            usage: wgpu::BufferUsages::STORAGE,
        });

        // ---------------- текстуры граней ----------------
        let mut height_textures      = Vec::new();
        let mut height_texture_views = Vec::new();
        let mut cloud_textures       = Vec::new();
        let mut cloud_views          = Vec::new();

        for _ in 0..6u32 {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                size: wgpu::Extent3d { width: TEX_SIZE, height: TEX_SIZE, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                label: Some("Terrain Field"),
                view_formats: &[],
            });
            height_texture_views.push(texture.create_view(&wgpu::TextureViewDescriptor::default()));
            height_textures.push(texture);

            let cloud = device.create_texture(&wgpu::TextureDescriptor {
                size: wgpu::Extent3d { width: CLOUD_N, height: CLOUD_N, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                label: Some("Cloud Field"),
                view_formats: &[],
            });
            cloud_views.push(cloud.create_view(&wgpu::TextureViewDescriptor::default()));
            cloud_textures.push(cloud);
        }

        // ---------------- compute layout ----------------
        let compute_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba8Unorm,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
                label: Some("compute_bind_group_layout"),
            });

        let mut params_buffers      = Vec::new();
        let mut compute_bind_groups = Vec::new();

        for face_id in 0..6u32 {
            let p = TerrainParams { seed: SEED, resolution: TEX_SIZE, face_id, debug: 0 };
            let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Params Buffer"),
                contents: bytemuck::cast_slice(&[p]),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });

            compute_bind_groups.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &compute_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&height_texture_views[face_id as usize]),
                    },
                    wgpu::BindGroupEntry { binding: 2, resource: plates_buffer.as_entire_binding() },
                ],
                label: Some("Compute Bind Group"),
            }));

            params_buffers.push(params_buffer);
        }

        // ---------------- облака: генерация ----------------
        let cloud_compute_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba8Unorm,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
                label: Some("cloud_compute_layout"),
            });

        let mut cloud_params      = Vec::new();
        let mut cloud_bind_groups = Vec::new();
        for face_id in 0..6u32 {
            let cp = CloudParams { time: 0.0, resolution: CLOUD_N, face_id, seed: SEED };
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Cloud Params"),
                contents: bytemuck::cast_slice(&[cp]),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            cloud_bind_groups.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &cloud_compute_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&cloud_views[face_id as usize]),
                    },
                ],
                label: Some("Cloud Compute BG"),
            }));
            cloud_params.push(buf);
        }

        // ---------------- шейдеры ----------------
        let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Compute Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/terrain_compute.wgsl").into()),
        });
        let cloud_compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Cloud Compute Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/cloud_compute.wgsl").into()),
        });
        let render_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Render Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/render.wgsl").into()),
        });
        let cloud_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Cloud Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/clouds.wgsl").into()),
        });
        let atmo_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Atmosphere Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/atmosphere.wgsl").into()),
        });

        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Compute Pipeline"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Compute Pipeline Layout"),
                bind_group_layouts: &[&compute_bind_group_layout],
                push_constant_ranges: &[],
            })),
            module: &compute_shader,
            entry_point: "cs_main",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        let cloud_compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Cloud Compute Pipeline"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Cloud Compute Pipeline Layout"),
                bind_group_layouts: &[&cloud_compute_layout],
                push_constant_ranges: &[],
            })),
            module: &cloud_compute_shader,
            entry_point: "cs_main",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        // ---------------- камера ----------------
        let cam_pos = camera.position();
        let camera_uniform = CameraUniform {
            view_proj: camera.view_proj().to_cols_array_2d(),
            camera_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 1.0],
            sun_dir: SUN_DIR,
            flags: [0.0; 4],
        };
        let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Camera Buffer"),
            contents: bytemuck::cast_slice(&[camera_uniform]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let camera_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
                label: Some("camera_bind_group_layout"),
            });

        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &camera_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
            label: Some("camera_bind_group"),
        });

        // ---------------- массив текстур ----------------
        let render_tex_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: Some(std::num::NonZeroU32::new(6).unwrap()),
                    },
                    // поле облаков для теней на поверхности
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: Some(std::num::NonZeroU32::new(6).unwrap()),
                    },
                ],
                label: Some("render_tex_bind_group_layout"),
            });

        let tex_views: Vec<&wgpu::TextureView> = height_texture_views.iter().collect();
        let cloud_cv: Vec<&wgpu::TextureView> = cloud_views.iter().collect();
        let render_tex_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &render_tex_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureViewArray(&tex_views),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureViewArray(&cloud_cv),
                },
            ],
            label: Some("render_tex_bind_group"),
        });

        // ---------------- облака: выборка при рендере ----------------
        let cloud_render_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: Some(std::num::NonZeroU32::new(6).unwrap()),
                }],
                label: Some("cloud_render_layout"),
            });
        let cloud_render_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &cloud_render_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureViewArray(&cloud_cv),
            }],
            label: Some("cloud_render_bind_group"),
        });

        // ---------------- блендинг слоёв ----------------
        let premul = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::REPLACE,
        };
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::REPLACE,
        };

        // только позиция: оболочке хватает первой атрибуции Vertex
        let shell_vb_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            }],
        };

        let cloud_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Cloud Pipeline"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Cloud Pipeline Layout"),
                bind_group_layouts: &[&camera_bind_group_layout, &cloud_render_layout],
                push_constant_ranges: &[],
            })),
            vertex: wgpu::VertexState {
                module: &cloud_shader,
                entry_point: "vs_main",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[shell_vb_layout.clone()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &cloud_shader,
                entry_point: "fs_main",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(premul),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 1, mask: !0, alpha_to_coverage_enabled: false,
            },
            multiview: None,
        });

        let atmo_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Atmosphere Pipeline"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Atmosphere Pipeline Layout"),
                bind_group_layouts: &[&camera_bind_group_layout],
                push_constant_ranges: &[],
            })),
            vertex: wgpu::VertexState {
                module: &atmo_shader,
                entry_point: "vs_main",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[shell_vb_layout],
            },
            fragment: Some(wgpu::FragmentState {
                module: &atmo_shader,
                entry_point: "fs_main",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(additive),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 1, mask: !0, alpha_to_coverage_enabled: false,
            },
            multiview: None,
        });

        // ---------------- render pipeline ----------------
        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Render Pipeline"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Render Pipeline Layout"),
                bind_group_layouts: &[&camera_bind_group_layout, &render_tex_bind_group_layout],
                push_constant_ranges: &[],
            })),
            vertex: wgpu::VertexState {
                module: &render_shader,
                entry_point: "vs_main",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Uint32
                    ],
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &render_shader,
                entry_point: "fs_main",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                // рельеф перекрывает атмосферу: ободок замыкается на поверхность
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 1, mask: !0, alpha_to_coverage_enabled: false,
            },
            multiview: None,
        });

        // ---------------- геометрия ----------------
        let (vertices, indices) = generate_cubesphere_geometry(MESH_RES);
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Vertex Buffer"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Index Buffer"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        // грубая оболочка для облаков и атмосферы
        let (shell_v, shell_i) = generate_cubesphere_geometry(SHELL_RES);
        let shell_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Shell Vertex Buffer"),
            contents: bytemuck::cast_slice(&shell_v),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let shell_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Shell Index Buffer"),
            contents: bytemuck::cast_slice(&shell_i),
            usage: wgpu::BufferUsages::INDEX,
        });

        let (depth_texture, depth_texture_view) =
            Self::create_depth(&device, size.width, size.height);

        // ---------------- первичная генерация ----------------
        let mut encoder = device.create_command_encoder(
            &wgpu::CommandEncoderDescriptor { label: Some("Init Compute") });
        {
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Init Pass"), timestamp_writes: None,
            });
            cp.set_pipeline(&compute_pipeline);
            let wg = (TEX_SIZE + 7) / 8;
            for bg in &compute_bind_groups {
                cp.set_bind_group(0, bg, &[]);
                cp.dispatch_workgroups(wg, wg, 1);
            }
        }
        queue.submit(Some(encoder.finish()));

        Self {
            surface, device, queue, config,
            render_pipeline, cloud_pipeline, atmo_pipeline,
            compute_pipeline, cloud_compute_pipeline,
            vertex_buffer, index_buffer, num_indices: indices.len() as u32,
            shell_vb, shell_ib, shell_indices: shell_i.len() as u32,
            camera_buffer, camera_bind_group,
            height_textures, height_texture_views, compute_bind_groups, render_tex_bind_group,
            cloud_textures, cloud_views, cloud_bind_groups, cloud_params, cloud_render_bind_group,
            depth_texture, depth_texture_view,
            params_buffers, _plates_buffer: plates_buffer,
            debug: 0, show_clouds: true, show_atmo: true, time: 0.0,
        }
    }

    fn create_depth(device: &wgpu::Device, w: u32, h: u32) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            size: wgpu::Extent3d {
                width: w.max(1), height: h.max(1), depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            label: Some("Depth Texture"),
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    pub fn recompute(&mut self, debug: u32) {
        self.debug = debug;

        for (i, buf) in self.params_buffers.iter().enumerate() {
            let p = TerrainParams {
                seed: SEED,
                resolution: TEX_SIZE,
                face_id: i as u32,
                debug,
            };
            self.queue.write_buffer(buf, 0, bytemuck::cast_slice(&[p]));
        }

        let mut enc = self.device.create_command_encoder(
            &wgpu::CommandEncoderDescriptor { label: Some("Recompute") });
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Recompute Pass"), timestamp_writes: None,
            });
            cp.set_pipeline(&self.compute_pipeline);
            let wg = (TEX_SIZE + 7) / 8;
            for bg in &self.compute_bind_groups {
                cp.set_bind_group(0, bg, &[]);
                cp.dispatch_workgroups(wg, wg, 1);
            }
        }
        self.queue.submit(Some(enc.finish()));
    }

    pub fn update_camera(&self, camera: &Camera) {
        let p = camera.position();
        let u = CameraUniform {
            view_proj: camera.view_proj().to_cols_array_2d(),
            camera_pos: [p.x, p.y, p.z, 1.0],
            sun_dir: SUN_DIR,
            flags: [self.debug as f32,
                    if self.show_clouds { 1.0 } else { 0.0 },
                    if self.show_atmo { 1.0 } else { 0.0 },
                    self.time],
        };
        self.queue.write_buffer(&self.camera_buffer, 0, bytemuck::cast_slice(&[u]));
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 { return; }
        self.config.width  = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);

        let (tex, view) = Self::create_depth(&self.device, width, height);
        self.depth_texture = tex;
        self.depth_texture_view = view;
    }

    pub fn render(&mut self) {
        self.time += 0.008;

        // время движения облаков — в их uniform
        for (i, buf) in self.cloud_params.iter().enumerate() {
            let cp = CloudParams { time: self.time, resolution: CLOUD_N, face_id: i as u32, seed: SEED };
            self.queue.write_buffer(buf, 0, bytemuck::cast_slice(&[cp]));
        }

        let output = self.surface.get_current_texture().unwrap();
        let view = output.texture.create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self.device.create_command_encoder(
            &wgpu::CommandEncoderDescriptor { label: Some("Render Encoder") });

        // поле облаков пересчитывается каждый кадр
        {
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Cloud Compute Pass"), timestamp_writes: None,
            });
            cp.set_pipeline(&self.cloud_compute_pipeline);
            let wg = (CLOUD_N + 7) / 8;
            for bg in &self.cloud_bind_groups {
                cp.set_bind_group(0, bg, &[]);
                cp.dispatch_workgroups(wg, wg, 1);
            }
        }

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Render Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_texture_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            pass.set_bind_group(0, &self.camera_bind_group, &[]);

            pass.set_pipeline(&self.render_pipeline);
            pass.set_bind_group(1, &self.render_tex_bind_group, &[]);
            pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
            pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.num_indices, 0, 0..1);

            if self.show_clouds {
                pass.set_pipeline(&self.cloud_pipeline);
                pass.set_bind_group(1, &self.cloud_render_bind_group, &[]);
                pass.set_vertex_buffer(0, self.shell_vb.slice(..));
                pass.set_index_buffer(self.shell_ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..self.shell_indices, 0, 0..1);
            }

            if self.show_atmo {
                pass.set_pipeline(&self.atmo_pipeline);
                pass.set_vertex_buffer(0, self.shell_vb.slice(..));
                pass.set_index_buffer(self.shell_ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..self.shell_indices, 0, 0..1);
            }
        }

        self.queue.submit(Some(encoder.finish()));
        output.present();
    }
}