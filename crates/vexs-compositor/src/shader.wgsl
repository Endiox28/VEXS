// VEXS 2D compositing shader (transform, UV crop, Chroma Key, color grading, rounded mask).

struct DrawUniforms {
    // [x, y, width, height] in canvas pixels (top-left origin).
    dest_rect: vec4<f32>,
    // [u_min, v_min, u_max, v_max] in normalized texture coordinates.
    uv_bounds: vec4<f32>,
    // [r, g, b, a] multiplicative color & opacity.
    tint_color: vec4<f32>,
    // [canvas_width, canvas_height, rotation_rad, force_opaque (>0.5 forces alpha=1.0)].
    canvas_params: vec4<f32>,
    // [chroma_enabled, color_corr_enabled, border_radius_px, 0.0].
    filter_flags: vec4<f32>,
    // [key_r, key_g, key_b, similarity].
    chroma_params: vec4<f32>,
    // [smoothness, spill_reduction, 0.0, 0.0].
    chroma_extra: vec4<f32>,
    // [brightness, contrast, saturation, gamma].
    color_corr: vec4<f32>,
    // [border_thickness_px, border_r, border_g, border_b].
    border_params: vec4<f32>,
    // [border_a, shadow_offset_x, shadow_offset_y, shadow_blur_px].
    border_extra: vec4<f32>,
    // [shadow_r, shadow_g, shadow_b, shadow_a].
    shadow_color: vec4<f32>,
}

@group(0) @binding(0)
var source_texture: texture_2d<f32>;

@group(0) @binding(1)
var source_sampler: sampler;

@group(1) @binding(0)
var<uniform> uniforms: DrawUniforms;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) tex_uv: vec2<f32>,
    @location(1) local_uv: vec2<f32>,
}

fn rgb_to_cbcr(c: vec3<f32>) -> vec2<f32> {
    let cb = -0.168736 * c.r - 0.331264 * c.g + 0.5 * c.b;
    let cr = 0.5 * c.r - 0.418688 * c.g - 0.081312 * c.b;
    return vec2<f32>(cb, cr);
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
    );

    let local = corners[vertex_index];
    let size = uniforms.dest_rect.zw;
    let center = uniforms.dest_rect.xy + size * 0.5;
    let local_px = (local - vec2<f32>(0.5, 0.5)) * size;

    let angle = uniforms.canvas_params.z;
    let c = cos(angle);
    let s = sin(angle);
    let rotated_px = vec2<f32>(
        local_px.x * c - local_px.y * s,
        local_px.x * s + local_px.y * c,
    );

    let canvas_px = center + rotated_px;
    let canvas_w = max(uniforms.canvas_params.x, 1.0);
    let canvas_h = max(uniforms.canvas_params.y, 1.0);

    let ndc_x = (canvas_px.x / canvas_w) * 2.0 - 1.0;
    let ndc_y = 1.0 - (canvas_px.y / canvas_h) * 2.0;

    var out: VertexOutput;
    out.clip_position = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.tex_uv = vec2<f32>(
        mix(uniforms.uv_bounds.x, uniforms.uv_bounds.z, local.x),
        mix(uniforms.uv_bounds.y, uniforms.uv_bounds.w, local.y),
    );
    out.local_uv = local;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let sampled = textureSample(source_texture, source_sampler, in.tex_uv);
    var rgb = sampled.rgb;
    var alpha = select(sampled.a, 1.0, uniforms.canvas_params.w > 0.5);

    // 1. Chroma Key (YCbCr distance + spill suppression).
    if uniforms.filter_flags.x > 0.5 {
        let dist = distance(rgb_to_cbcr(rgb), rgb_to_cbcr(uniforms.chroma_params.rgb));
        let sim = uniforms.chroma_params.w;
        let feather = max(uniforms.chroma_extra.x, 0.001);
        let key_alpha = smoothstep(sim, sim + feather, dist);
        alpha = alpha * key_alpha;

        let spill_factor = (1.0 - smoothstep(sim, sim + feather * 2.5, dist)) * uniforms.chroma_extra.y;
        let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        rgb = mix(rgb, vec3<f32>(luma), clamp(spill_factor, 0.0, 1.0));
    }

    // 2. Color Correction (gamma, contrast, brightness, saturation).
    if uniforms.filter_flags.y > 0.5 {
        let gamma = max(uniforms.color_corr.w, 0.05);
        rgb = pow(max(rgb, vec3<f32>(0.0)), vec3<f32>(1.0 / gamma));
        rgb = (rgb - vec3<f32>(0.5)) * uniforms.color_corr.y + vec3<f32>(0.5) + vec3<f32>(uniforms.color_corr.x);
        let luma_cc = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        rgb = clamp(mix(vec3<f32>(luma_cc), rgb, uniforms.color_corr.z), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // 3. Anti-aliased Rounded Mask SDF + Border + Drop Shadow in destination pixels.
    let border_t = max(uniforms.border_params.x, 0.0);
    let shadow_a = clamp(uniforms.shadow_color.a, 0.0, 1.0);
    if uniforms.filter_flags.z > 0.5 || border_t > 0.5 || shadow_a > 0.001 {
        let half_size = max(uniforms.dest_rect.zw * 0.5, vec2<f32>(1.0, 1.0));
        let shadow_off = uniforms.border_extra.yz;
        let shadow_blur = max(uniforms.border_extra.w, 0.0);
        let pad = select(
            0.0,
            min(max(abs(shadow_off.x), abs(shadow_off.y)) + shadow_blur, min(half_size.x, half_size.y) * 0.25),
            shadow_a > 0.001,
        );
        let box_half = max(half_size - vec2<f32>(pad, pad), vec2<f32>(1.0, 1.0));
        let radius = min(max(uniforms.filter_flags.z, 0.0), min(box_half.x, box_half.y));
        let center_shift = select(vec2<f32>(0.0, 0.0), -shadow_off * 0.5, shadow_a > 0.001);
        let p = (in.local_uv - vec2<f32>(0.5, 0.5)) * uniforms.dest_rect.zw - center_shift;

        let q = abs(p) - (box_half - vec2<f32>(radius, radius));
        let sdf = length(max(q, vec2<f32>(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - radius;
        let shape_cov = clamp(0.5 - sdf, 0.0, 1.0);

        var fg_rgb = rgb;
        var fg_alpha = alpha * shape_cov;

        if border_t > 0.5 {
            let border_cov = shape_cov * smoothstep(-border_t - 0.5, -border_t + 0.5, sdf) * uniforms.border_extra.x;
            fg_rgb = mix(fg_rgb, uniforms.border_params.yzw, border_cov);
            fg_alpha = max(fg_alpha, border_cov);
        }

        if shadow_a > 0.001 {
            let p_sh = p - shadow_off;
            let q_sh = abs(p_sh) - (box_half - vec2<f32>(radius, radius));
            let sdf_sh = length(max(q_sh, vec2<f32>(0.0, 0.0))) + min(max(q_sh.x, q_sh.y), 0.0) - radius;
            let blur = max(shadow_blur, 1.0);
            let sh_cov = (1.0 - smoothstep(-blur * 0.25, blur, sdf_sh)) * shadow_a;
            let out_a = fg_alpha + sh_cov * (1.0 - fg_alpha);
            if out_a > 0.0001 {
                rgb = (fg_rgb * fg_alpha + uniforms.shadow_color.rgb * sh_cov * (1.0 - fg_alpha)) / out_a;
            }
            alpha = out_a;
        } else {
            rgb = fg_rgb;
            alpha = fg_alpha;
        }
    }

    return vec4<f32>(rgb, alpha) * uniforms.tint_color;
}
