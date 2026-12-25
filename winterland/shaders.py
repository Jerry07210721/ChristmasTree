"""GLSL programs for the HDR winter scene (pure code, no textures/models)."""
from __future__ import annotations

HDR = "#version 330\n"

COMMON = """
const vec3 KEY_DIR = vec3(0.450, 0.365, 0.815);
const vec3 KEY_COLOR = vec3(0.30, 0.40, 0.62);
const vec3 AMB_SKY = vec3(0.060, 0.090, 0.160);
const vec3 AMB_GND = vec3(0.018, 0.027, 0.050);
const vec3 WARM_POS = vec3(0.0, 5.0, 3.4);
const vec3 WARM_COL = vec3(1.0, 0.50, 0.18);
const vec3 BASE_POS = vec3(-1.0, 1.6, 2.6);
const vec3 BASE_COL = vec3(1.0, 0.60, 0.26);
const vec3 COOL_POS = vec3(-3.0, 7.5, 2.2);
const vec3 COOL_COL = vec3(0.18, 0.52, 1.0);
const vec3 FOG_COLOR = vec3(0.028, 0.045, 0.092);

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}
float hash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}
float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i), b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0)), d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
float fbm(vec2 p) {
    float v = 0.0, w = 0.5;
    mat2 m = mat2(1.6, 1.2, -1.2, 1.6);
    for (int i = 0; i < 4; i++) {
        v += w * vnoise(p);
        p = m * p + 7.3;
        w *= 0.5;
    }
    return v / 0.9375;
}
vec3 pl_point(vec3 pos, vec3 N, vec3 lp, vec3 lc, float k) {
    vec3 L = lp - pos;
    float d2 = dot(L, L);
    L *= inversesqrt(max(d2, 1e-4));
    return lc * (1.0 / (1.0 + d2 * k)) * max(dot(N, L), 0.0);
}
float fog_amount(vec3 pos, vec3 eye, float density) {
    float d = length(eye - pos) * density;
    return 1.0 - exp(-pow(d, 1.55));
}
"""

FULLSCREEN_VS = HDR + """
in vec2 in_pos;
out vec2 uv;
void main() {
    uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.9999, 1.0);
}
"""

# ---------------------------------------------------------------------------
# Sky: star layers, Milky Way, detailed moon, aurora curtains, horizon haze
# ---------------------------------------------------------------------------
SKY_FS = HDR + COMMON + """
in vec2 uv;
out vec4 fragColor;
uniform mat4 inv_vp;
uniform vec3 eye;
uniform float time;
uniform bool show_stars, show_galaxy, show_moon, show_aurora;

float vnoise3(vec3 p) {
    vec3 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i + vec3(0.0, 0.0, 0.0));
    float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
    float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
    float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
    float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
    float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
    float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
    float n111 = hash31(i + vec3(1.0, 1.0, 1.0));
    return mix(mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
               mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y), f.z);
}
float fbm3(vec3 p) {
    float v = 0.0, w = 0.5;
    for (int i = 0; i < 3; i++) {
        v += w * vnoise3(p);
        p = p * 2.03 + vec3(7.1, 3.7, 5.3);
        w *= 0.5;
    }
    return v / 0.875;
}
vec3 star_layer(vec2 sp, float scale, float density, float t) {
    // azimuth wraps by an integer number of cells so the star field has no seam at the back
    float period = max(1.0, floor(scale * 6.2831853 + 0.5));
    vec2 g = vec2(sp.x * period / 6.2831853, sp.y * scale);
    vec2 cell = floor(g);
    vec2 f = fract(g);
    vec3 col = vec3(0.0);
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            vec2 o = vec2(float(i), float(j));
            vec2 id = vec2(mod(cell.x + o.x, period), cell.y + o.y);
            float rnd = hash21(id + 3.17);
            if (rnd > density) continue;
            vec2 rp = vec2(hash21(id + 11.7), hash21(id + 27.3));
            vec2 d = o + rp - f;
            float r2 = dot(d, d);
            float sz = mix(0.042, 0.105, hash21(id + 5.5));
            float core = exp(-r2 / (sz * sz * 0.22));
            float glow = exp(-r2 / (sz * sz * 2.2)) * 0.22;
            float tw = 0.70 + 0.30 * sin(t * (1.1 + 2.2 * hash21(id + 7.1)) + rnd * 83.0);
            float temp = hash21(id + 2.2);
            vec3 tint = mix(vec3(0.62, 0.78, 1.0), vec3(1.0, 0.86, 0.66), temp * temp);
            float mag = 0.35 + 1.35 * pow(hash21(id + 9.4), 2.0);
            col += tint * (core + glow) * tw * mag;
        }
    }
    return col;
}

void main() {
    vec4 fp = inv_vp * vec4(uv * 2.0 - 1.0, 1.0, 1.0);
    vec3 dir = normalize(fp.xyz / fp.w - eye);
    float h = clamp(dir.y, 0.0, 1.0);
    float az = atan(dir.x, -dir.z);
    float el = asin(clamp(dir.y, -1.0, 1.0));
    vec2 sp = vec2(az, el);

    vec3 hor = vec3(0.060, 0.088, 0.165);
    vec3 mid = vec3(0.020, 0.040, 0.095);
    vec3 zen = vec3(0.005, 0.011, 0.038);
    vec3 col = mix(hor, mid, smoothstep(0.0, 0.16, h));
    col = mix(col, zen, smoothstep(0.12, 0.62, h));
    float hz = exp(-h * 9.0);
    col += vec3(0.060, 0.028, 0.075) * hz * (0.55 + 0.45 * sin(az * 2.0 + 0.6));
    col += vec3(0.010, 0.012, 0.020) * fbm3(dir * 3.0 + vec3(1.7, time * 0.003, 1.1)) * smoothstep(0.02, 0.2, h);

    float vis = smoothstep(0.0, 0.10, dir.y);

    // Milky Way band: spherical 3D noise, seamless across the whole sky
    if (show_galaxy) {
        vec3 gn = normalize(vec3(0.40, 0.78, 0.48));
        float band = dot(dir, gn) + 0.10 * (fbm3(dir * 2.2 + vec3(4.0, 1.0, 8.0)) - 0.5);
        float mist = exp(-band * band * 30.0);
        float dust = fbm3(dir * 8.5 + vec3(4.0));
        float clump = fbm3(dir * 24.0 + vec3(9.0));
        float lanes = smoothstep(0.52, 0.70, fbm3(dir * 6.5 + vec3(21.0)));
        vec3 mw = mix(vec3(0.09, 0.16, 0.27), vec3(0.28, 0.15, 0.30), dust);
        col += mist * vis * (0.30 + 0.85 * dust) * (0.40 + 0.60 * clump) * mw * (1.0 - 0.55 * lanes) * 0.95;
        col += mist * vis * star_layer(sp, 760.0, 0.42, time) * vec3(0.55, 0.66, 0.85) * 0.42;
    }

    // Stars
    if (show_stars) {
        col += vis * star_layer(sp, 185.0, 0.30, time) * 0.95;
        col += vis * star_layer(sp + vec2(0.37, 0.11), 86.0, 0.16, time) * 1.35;
        col += vis * star_layer(sp + vec2(0.71, 0.53), 330.0, 0.28, time) * 0.55;
    }

    // Aurora: three sparse drifting ribbons wrapping the full 360 degrees
    if (show_aurora) {
        vec3 acol = vec3(0.0);
        for (int i = 0; i < 3; i++) {
            float fi = float(i);
            float drift = time * (0.010 + 0.003 * fi) * (i == 1 ? -1.35 : 1.0);
            float ang = az + drift;
            float band = 0.146 + fi * 0.027
                       + 0.040 * sin(ang + fi * 2.15 + 0.42 * sin(2.0 * ang + fi * 1.4))
                       + 0.017 * sin(2.0 * ang - fi * 1.25 + time * 0.032)
                       + 0.007 * sin(3.0 * ang + fi * 0.8 - time * 0.019);
            float d = el - band;
            float width = 0.011 + 0.004 * fi;
            float curtain = smoothstep(-width, width * 0.60, d) * exp(-max(d, 0.0) * (3.8 + 1.1 * fi));
            // wispy shafts sampled on a circle so every ribbon stays seamless around the horizon
            float lean = (i == 0) ? 0.16 : ((i == 1) ? -0.30 : 0.24);
            float R = 15.0 - 1.5 * fi;
            vec3 q = vec3(cos(ang) * R, sin(ang) * R, fi * 11.3 + time * 0.070 + d * lean * 26.0);
            float r1 = vnoise3(q * 0.45);
            float r2 = vnoise3(q * 1.10 + vec3(3.0, 1.0, 5.0));
            float r3 = vnoise3(q * 2.20 + vec3(-2.0, 7.0, 1.0));
            float ray = smoothstep(0.20, 0.82, 0.58 * r1 + 0.34 * r2 + 0.18 * r3 + 0.08);
            float arc = smoothstep(0.18, 0.72, vnoise3(vec3(cos(ang) * 2.6, sin(ang) * 2.6, fi * 13.7 + time * 0.012)));
            float region = 0.30 + 0.70 * smoothstep(-0.65, 0.45, 0.72 * sin(ang + fi * 2.35) + 0.28 * sin(2.0 * ang + fi * 1.7));
            vec3 gc = mix(vec3(0.05, 0.92, 0.46), vec3(0.07, 0.62, 0.98), smoothstep(0.0, 0.080, d));
            gc = mix(gc, vec3(0.42, 0.24, 0.88), smoothstep(0.08, 0.22, d));
            float energy = curtain * (0.16 + 0.84 * ray) * (0.55 + 0.45 * arc) * region * (0.82 - 0.14 * fi);
            acol += gc * energy;
            acol += vec3(0.05, 0.36, 0.27) * exp(-max(d, 0.0) * 2.2)
                  * (1.0 - smoothstep(-0.05, 0.005, d)) * region * 0.04;
        }
        col += acol * smoothstep(-0.015, 0.055, el);
    }

    // Moon
    vec3 moonDir = normalize(vec3(0.33, 0.135, -0.935));
    float md = max(dot(dir, moonDir), 0.0);
    float halo = (pow(md, 520.0) * 0.42 + pow(md, 46.0) * 0.14 + pow(md, 9.0) * 0.050) * vis;
    if (show_moon) {
        col += vec3(0.66, 0.76, 1.0) * halo;
        float ang = acos(clamp(dot(dir, moonDir), -1.0, 1.0));
        if (ang < 0.05) {
            vec3 mr = normalize(cross(vec3(0.0, 1.0, 0.0), moonDir));
            vec3 mu = cross(moonDir, mr);
            vec2 mp = vec2(dot(dir, mr), dot(dir, mu)) / 0.033;
            float rr = length(mp);
            float disc = 1.0 - smoothstep(0.955, 1.0, rr);
            float limb = sqrt(max(0.0, 1.0 - rr * rr * 0.96));
            float maria = fbm(mp * 2.9 + vec2(4.3, 1.7));
            float crisp = fbm(mp * 9.0 - vec2(2.0, 5.0));
            float crater = smoothstep(0.60, 0.80, crisp) * smoothstep(0.58, 0.28, fbm(mp * 2.2 + 9.0));
            vec3 mc = vec3(0.92, 0.94, 0.99) * (0.56 + 0.48 * maria) * (0.44 + 0.56 * limb);
            mc = mix(mc, vec3(0.46, 0.54, 0.70), smoothstep(0.52, 0.78, maria) * 0.42);
            mc *= 1.0 - 0.36 * crater;
            mc += vec3(0.9, 0.8, 0.65) * pow(max(0.0, dot(normalize(vec3(mp, limb + 0.4)), normalize(vec3(-0.45, 0.45, 0.8)))), 6.0) * 0.18;
            col = mix(col * (1.0 - 0.82 * disc), mc * 1.32, disc);
        }
    }
    fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"""

# ---------------------------------------------------------------------------
# Foliage: needles, snow pillows, saplings, reeds
# ---------------------------------------------------------------------------
MESH_LIT_VS = HDR + """
in vec3 in_pos;
in vec3 in_normal;
uniform mat4 vp;
out vec3 v_pos;
out vec3 v_nrm;
void main() {
    v_pos = in_pos;
    v_nrm = in_normal;
    gl_Position = vp * vec4(in_pos, 1.0);
}
"""

FOLIAGE_VS = HDR + """
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_color;
in float in_frost;
uniform mat4 vp;
out vec3 v_pos;
out vec3 v_nrm;
out vec3 v_col;
out float v_frost;
void main() {
    v_pos = in_pos;
    v_nrm = in_normal;
    v_col = in_color;
    v_frost = in_frost;
    gl_Position = vp * vec4(in_pos, 1.0);
}
"""

FOLIAGE_FS = HDR + COMMON + """
in vec3 v_pos;
in vec3 v_nrm;
in vec3 v_col;
in float v_frost;
out vec4 fragColor;
uniform vec3 eye;
uniform float time;
uniform float clip_y;

void main() {
    if (v_pos.y < clip_y) discard;
    vec3 V = normalize(eye - v_pos);
    vec3 N = normalize(v_nrm);
    if (dot(N, V) < 0.0) N = -N;
    float frost = clamp(v_frost, 0.0, 1.0);
    vec3 alb = v_col;
    float grain = vnoise(v_pos.xz * 24.0 + v_pos.y * 17.0);
    alb = mix(alb, vec3(0.55, 0.66, 0.84) * (0.86 + 0.20 * grain), frost * 0.90);
    // distant forest catches more hoar frost and moonlit snow dust
    float farForest = smoothstep(13.0, 24.0, length(v_pos.xz));
    float snowDust = smoothstep(0.26, 0.82, N.y) * (0.30 + 0.70 * frost + 0.24 * farForest);
    alb = mix(alb, vec3(0.46, 0.57, 0.75), snowDust * 0.46);
    alb = mix(alb, vec3(0.10, 0.16, 0.23), farForest * 0.15);

    vec3 col = alb * mix(AMB_GND, AMB_SKY, N.y * 0.5 + 0.5) * 1.55;
    col += alb * vec3(0.07, 0.11, 0.18) * farForest;
    float ndk = max(dot(N, KEY_DIR), 0.0);
    col += alb * KEY_COLOR * (0.30 + 1.10 * ndk);
    // cold rim sheen from the moon and sky
    col += alb * vec3(0.30, 0.45, 0.72) * pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 3.0) * 0.85;

    // warm tree lights + cool rim light
    vec3 Lw = WARM_POS - v_pos;
    float dw2 = dot(Lw, Lw);
    vec3 Lwn = Lw * inversesqrt(max(dw2, 1e-4));
    col += alb * WARM_COL * (1.0 / (1.0 + dw2 * 0.070)) * (0.55 + 0.95 * max(dot(N, Lwn), 0.0)) * 1.35;
    vec3 Lb = BASE_POS - v_pos;
    float db2 = dot(Lb, Lb);
    vec3 Lbn = Lb * inversesqrt(max(db2, 1e-4));
    col += alb * BASE_COL * (1.0 / (1.0 + db2 * 0.10)) * (0.55 + 0.90 * max(dot(N, Lbn), 0.0)) * 1.15;
    vec3 Lc = COOL_POS - v_pos;
    float dc2 = dot(Lc, Lc);
    vec3 Lcn = Lc * inversesqrt(max(dc2, 1e-4));
    col += alb * COOL_COL * (1.0 / (1.0 + dc2 * 0.055)) * (0.45 + 0.95 * max(dot(N, Lcn), 0.0)) * 0.95;

    // light bleeding through needles towards the festive lights
    float trans = pow(clamp(dot(-V, Lwn), 0.0, 1.0), 2.2) / (1.0 + dw2 * 0.035);
    col += alb * vec3(1.0, 0.55, 0.20) * trans * (0.85 + 0.7 * frost) * 0.85;

    // sharp moonlit frost glints
    float glintFade = 1.0 - smoothstep(18.0, 55.0, length(eye - v_pos));
    if (frost > 0.25) {
        vec3 g = floor(v_pos * 42.0);
        float r = hash31(g);
        float tw = 0.5 + 0.5 * sin(time * 3.2 + r * 70.0 + dot(V, vec3(13.0, 7.0, 9.0)));
        col += vec3(0.74, 0.88, 1.0) * step(0.982, r) * tw * frost * glintFade * (0.9 + 1.3 * ndk);
    }

    float fog = fog_amount(v_pos, eye, 0.0082);
    col = mix(col, FOG_COLOR, clamp(fog, 0.0, 0.92));
    fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"""

# ---------------------------------------------------------------------------
# Snow: terrain, mountains, sculpted islets, rocks, snow floes
# ---------------------------------------------------------------------------
SNOW_FS = HDR + COMMON + """
in vec3 v_pos;
in vec3 v_nrm;
out vec4 fragColor;
uniform vec3 eye;
uniform float time;
uniform float clip_y;
uniform int snow_mode; // 0 terrain, 1 mountains, 2 islets/rocks, 3 floes

void main() {
    if (v_pos.y < clip_y) discard;
    vec3 V = normalize(eye - v_pos);
    vec3 N = normalize(v_nrm);
    if (dot(N, V) < 0.0) N = -N;
    vec2 p = v_pos.xz;
    float dist = length(eye - v_pos);
    // snow floes feather into the black ice; taller snow mounds stay solid
    float outAlpha = 1.0;
    if (snow_mode == 3) {
        float feather = (v_pos.y - 0.006) / 0.075
                      + (fbm(p * 2.3 + 5.0) - 0.5) * 1.10
                      + (fbm(p * 6.5 - 2.0) - 0.5) * 0.45;
        outAlpha = smoothstep(0.0, 0.85, clamp(feather, 0.0, 1.0)) * 0.95;
        if (outAlpha < 0.02) discard;
    }

    // gentle broad wind drifts; high-frequency relief fades with distance to avoid moire
    float distFade = 1.0 - smoothstep(10.0, 34.0, dist);
    float midFade = 1.0 - smoothstep(20.0, 52.0, dist);
    float warp = 1.7 * sin(p.x * 0.35 + p.y * 0.24 + 2.0) + 1.3 * cos(p.y * 0.48 - p.x * 0.15);
    float ridgeMask = smoothstep(0.32, 0.74, fbm(p * 0.17 + vec2(2.0, 7.0)));
    float rip = cos((p.x * 0.55 + p.y * 0.32 + warp + 2.4 * fbm(p * 0.30 + 1.0)) * 2.1);
    vec2 sl = vec2(0.55, 0.32) * rip * 0.075 * (snow_mode == 1 ? 0.45 : 0.45 + 0.55 * ridgeMask) * midFade;
    sl += vec2(fbm(p * 0.42 + vec2(1.0, 8.0)) - 0.5, fbm(p * 0.42 + vec2(6.0, 2.0)) - 0.5) * 0.24 * distFade;
    if (snow_mode == 1) sl *= 0.65;
    vec3 T = normalize(vec3(1.0, 0.0, 0.0) - N * dot(N, vec3(1.0, 0.0, 0.0)) + vec3(1e-5, 0.0, 0.0));
    vec3 B = normalize(cross(N, T));
    vec3 Nw = normalize(N - T * sl.x - B * sl.y);

    float n1 = fbm(p * 0.28 + 3.0);
    float n2 = fbm(p * 1.45 - 7.0);
    float fineFade = 1.0 - smoothstep(14.0, 38.0, dist);
    float n3 = fbm(p * 4.2 + 11.0) * fineFade;
    vec3 snowLo = vec3(0.14, 0.21, 0.34);
    vec3 snowHi = vec3(0.48, 0.58, 0.74);
    vec3 alb = mix(snowLo, snowHi, clamp(0.29 + 0.56 * n1 + 0.24 * n2 + 0.10 * n3, 0.0, 1.0));
    // wind-scoured crusts and shallow drifts give broad painterly variation
    float crust = smoothstep(0.60, 0.84, fbm(p * 0.85 + vec2(8.0, 3.0)));
    alb = mix(alb, vec3(0.10, 0.16, 0.27), crust * 0.30);
    float drift = smoothstep(0.50, 0.82, fbm(p * 0.36 + vec2(-4.0, 9.0)));
    alb = mix(alb, vec3(0.50, 0.58, 0.72), drift * 0.26);
    // wind-combed powder streaks add soft directional texture without periodic aliasing
    float streak = fbm(vec2(p.x * 0.16 + p.y * 0.05, p.y * 0.62 - p.x * 0.18) + vec2(6.0, 2.0));
    alb *= 0.94 + 0.12 * streak;

    // exposed rock on steep faces of mountains / boulders
    float steep = snow_mode == 1 ? smoothstep(0.24, 0.56, 1.0 - N.y) : smoothstep(0.40, 0.70, 1.0 - N.y);
    if (snow_mode == 1 || snow_mode == 2) {
        float strata = fbm(vec2(p.x * 0.42 + v_pos.y * 0.18, v_pos.y * 1.25 + p.y * 0.16) + 4.0);
        float fine = fbm(vec2(p.x * 2.2, v_pos.y * 3.1) + 1.5);
        float cracks = vnoise(vec2(p.x * 5.5, v_pos.y * 7.0));
        vec3 rock = mix(vec3(0.032, 0.045, 0.075), vec3(0.150, 0.180, 0.250), 0.35 + 0.55 * strata + 0.25 * fine);
        rock *= 0.60 + 0.55 * cracks;
        float rockMask = steep * clamp(0.35 + 0.70 * strata + 0.30 * fine, 0.0, 1.0) * (0.68 + 0.32 * vnoise(p * 3.0 + v_pos.y * 2.0));
        if (snow_mode == 1) {
            float outcrop = smoothstep(0.56, 0.78, fbm(vec2(p.x * 0.42, p.y * 0.30) + 12.0))
                          * smoothstep(4.0, 11.0, v_pos.y);
            rockMask = clamp(rockMask * 1.22 + outcrop * 0.62, 0.0, 0.92);
        }
        alb = mix(alb, rock, rockMask);
    }
    if (snow_mode == 3) alb = mix(alb, vec3(0.15, 0.21, 0.33), 0.55);

    // soft snow lighting
    vec3 col = alb * mix(AMB_GND, AMB_SKY, Nw.y * 0.5 + 0.5) * 0.88;
    float ndk = max(dot(Nw, KEY_DIR), 0.0);
    col += alb * KEY_COLOR * (0.15 + 1.30 * ndk);
    col += alb * WARM_COL * (1.0 / (1.0 + dot(WARM_POS - v_pos, WARM_POS - v_pos) * 0.040)) * (0.45 + 0.85 * max(dot(Nw, normalize(WARM_POS - v_pos)), 0.0)) * 1.55;
    col += alb * BASE_COL * (1.0 / (1.0 + dot(BASE_POS - v_pos, BASE_POS - v_pos) * 0.080)) * (0.45 + 0.85 * max(dot(Nw, normalize(BASE_POS - v_pos)), 0.0)) * 1.35;
    col += alb * COOL_COL * (1.0 / (1.0 + dot(COOL_POS - v_pos, COOL_POS - v_pos) * 0.036)) * (0.45 + 0.85 * max(dot(Nw, normalize(COOL_POS - v_pos)), 0.0)) * 1.0;

    // broad wind-packed tonal drift, no periodic stripes
    float tone = fbm(p * 0.26 + vec2(1.3, 5.7));
    col *= 0.92 + 0.16 * tone * (snow_mode == 1 ? 0.45 : 1.0);

    // cold atmospheric rim + powder back-scatter
    float rim = pow(1.0 - clamp(dot(Nw, V), 0.0, 1.0), 3.0);
    col += alb * vec3(0.16, 0.25, 0.44) * rim * 0.75;
    col += alb * vec3(0.055, 0.085, 0.155) * (1.0 - smoothstep(0.0, 0.7, N.y)) * 0.35;

    float fog = fog_amount(v_pos, eye, 0.0072);
    col = mix(col, FOG_COLOR, clamp(fog, 0.0, 0.94));
    fragColor = vec4(max(col, vec3(0.0)), outAlpha);
}
"""

# ---------------------------------------------------------------------------
# Ornaments
# ---------------------------------------------------------------------------
ORNAMENT_VS = HDR + """
in vec3 in_pos;
in vec3 in_normal;
in float in_part;
in vec3 in_center;
in float in_radius;
in vec3 in_color;
in float in_seed;
in float in_style;
uniform mat4 vp;
out vec3 v_pos;
out vec3 v_nrm;
out vec3 v_col;
out vec3 v_local;
out float v_part;
out float v_seed;
out float v_style;
void main() {
    v_pos = in_center + in_pos * in_radius;
    v_nrm = in_normal;
    v_col = in_color;
    v_local = in_pos;
    v_part = in_part;
    v_seed = in_seed;
    v_style = in_style;
    gl_Position = vp * vec4(v_pos, 1.0);
}
"""

ORNAMENT_FS = HDR + COMMON + """
in vec3 v_pos;
in vec3 v_nrm;
in vec3 v_col;
in vec3 v_local;
in float v_part;
in float v_seed;
in float v_style;
out vec4 fragColor;
uniform vec3 eye;
uniform float time;
uniform float clip_y;

vec3 spec_from(vec3 N, vec3 V, vec3 L, float shin) {
    vec3 H = normalize(L + V);
    return vec3(pow(max(dot(N, H), 0.0), shin));
}

void main() {
    if (v_pos.y < clip_y) discard;
    vec3 V = normalize(eye - v_pos);
    vec3 N = normalize(v_nrm);
    if (dot(N, V) < 0.0) N = -N;
    vec3 base = v_col;
    float metal = 0.0, gloss = 1.0;
    if (v_part > 0.5) {
        base = vec3(0.95, 0.66, 0.22);
        metal = 1.0;
    } else if (v_style > 0.5 && v_style < 1.5) {
        metal = 1.0;
    } else if (v_style > 1.5) {
        gloss = 0.42;
    }
    float matte = 1.0 - gloss;
    vec3 diffCol = base * (1.0 - 0.72 * metal);
    vec3 specCol = mix(vec3(1.0), base, metal);

    vec3 col = diffCol * mix(AMB_GND, AMB_SKY, N.y * 0.5 + 0.5) * 1.35;
    float ndk = max(dot(N, KEY_DIR), 0.0);
    col += diffCol * KEY_COLOR * (0.25 + 0.90 * ndk);
    col += specCol * KEY_COLOR * spec_from(N, V, KEY_DIR, mix(110.0, 380.0, metal) * gloss + 24.0) * (1.4 + 1.2 * metal) * gloss;

    // warm, base and cool point lights
    vec3 L = WARM_POS - v_pos; float d2 = dot(L, L); vec3 Ln = L * inversesqrt(d2);
    float att = 1.0 / (1.0 + d2 * 0.060);
    col += diffCol * WARM_COL * att * (0.25 + 0.85 * max(dot(N, Ln), 0.0)) * 2.0;
    col += specCol * WARM_COL * att * spec_from(N, V, Ln, mix(80.0, 300.0, metal) * gloss + 20.0) * (1.8 + 1.6 * metal) * gloss * 2.4;
    L = BASE_POS - v_pos; d2 = dot(L, L); Ln = L * inversesqrt(d2);
    att = 1.0 / (1.0 + d2 * 0.090);
    col += diffCol * BASE_COL * att * (0.25 + 0.85 * max(dot(N, Ln), 0.0)) * 1.9;
    col += specCol * BASE_COL * att * spec_from(N, V, Ln, 150.0 * gloss + 20.0) * (1.6 + 1.4 * metal) * gloss * 2.0;
    L = COOL_POS - v_pos; d2 = dot(L, L); Ln = L * inversesqrt(d2);
    att = 1.0 / (1.0 + d2 * 0.050);
    col += diffCol * COOL_COL * att * (0.25 + 0.85 * max(dot(N, Ln), 0.0)) * 1.5;
    col += specCol * COOL_COL * att * spec_from(N, V, Ln, 180.0 * gloss + 20.0) * (1.5 + 1.4 * metal) * gloss * 2.0;

    // mirrored environment hint
    vec3 R = reflect(-V, N);
    vec3 env = mix(vec3(0.020, 0.034, 0.070), vec3(0.095, 0.145, 0.260), smoothstep(-0.2, 0.8, R.y));
    env += vec3(1.0, 0.50, 0.18) * pow(max(dot(R, normalize(vec3(0.0, 0.2, 1.0))), 0.0), 5.0) * 0.80;
    env += vec3(0.30, 0.45, 0.75) * pow(max(dot(R, KEY_DIR), 0.0), 8.0) * 0.60;
    float fres = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 4.0);
    col += specCol * env * (0.35 + 0.65 * metal) * gloss + specCol * fres * 0.35 * gloss;

    // frosted baubles glitter
    if (v_part < 0.5 && v_style > 1.5) {
        float g = hash31(floor(N * 68.0 + v_seed * 21.0));
        float tw = 0.5 + 0.5 * sin(time * 3.1 + g * 60.0);
        col += base * step(0.80, g) * tw * (0.55 + 0.9 * max(N.y, 0.0)) * 2.4;
    }
    // delicate snow crown on some glossy baubles
    float snow = smoothstep(0.62, 0.92, N.y + 0.10 * sin(v_seed * 40.0)) * step(0.46, fract(v_seed * 7.31));
    snow *= step(v_part, 0.5) * step(v_style, 1.5);
    vec3 snowC = vec3(0.62, 0.74, 0.92) * (0.52 + 0.85 * ndk + 0.30 * max(dot(N, normalize(WARM_POS - v_pos)), 0.0));
    col = mix(col, snowC, snow * 0.55);

    float fog = fog_amount(v_pos, eye, 0.0082);
    col = mix(col, FOG_COLOR, clamp(fog, 0.0, 0.90));
    fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"""

# ---------------------------------------------------------------------------
# Gift boxes / waxed paper, satin ribbons & bows
# ---------------------------------------------------------------------------
GIFT_FS = HDR + COMMON + """
in vec3 v_pos;
in vec3 v_nrm;
in vec3 v_col;
in float v_kind;
out vec4 fragColor;
uniform vec3 eye;
uniform float time;
uniform float clip_y;

void main() {
    if (v_pos.y < clip_y) discard;
    vec3 V = normalize(eye - v_pos);
    vec3 N = normalize(v_nrm);
    if (dot(N, V) < 0.0) N = -N;
    bool ribbon = v_kind > 0.5;
    bool bow = v_kind > 1.5;
    vec3 base = v_col;
    float gloss = ribbon ? (bow ? 0.50 : 0.85) : 0.18;
    float metal = ribbon ? 0.72 : 0.0;
    if (!ribbon) {
        float pat = vnoise(vec2(v_pos.x * 6.5 + v_pos.y * 4.0, v_pos.z * 6.5 - v_pos.y * 3.0));
        base *= 0.86 + 0.24 * pat;
    }
    float ndk = max(dot(N, KEY_DIR), 0.0);
    // powder snow settled on upward faces
    float snow = smoothstep(0.55, 0.90, N.y) * (0.45 + 0.55 * vnoise(v_pos.xz * 3.1 + 2.0));
    base = mix(base, vec3(0.68, 0.80, 0.95), snow * 0.62 * (ribbon ? 0.55 : 1.0));

    vec3 diffCol = base * (1.0 - 0.70 * metal);
    vec3 specCol = mix(vec3(1.0), base, metal);
    vec3 col = diffCol * mix(AMB_GND, AMB_SKY, N.y * 0.5 + 0.5) * 1.35;
    col += diffCol * KEY_COLOR * (0.24 + 0.90 * ndk);
    vec3 H = normalize(KEY_DIR + V);
    col += specCol * KEY_COLOR * pow(max(dot(N, H), 0.0), mix(40.0, 240.0, metal) * gloss + 12.0) * (1.0 + 1.5 * metal) * gloss;

    vec3 L = WARM_POS - v_pos; float d2 = dot(L, L); vec3 Ln = L * inversesqrt(d2);
    float att = 1.0 / (1.0 + d2 * 0.060);
    col += diffCol * WARM_COL * att * (0.25 + 0.85 * max(dot(N, Ln), 0.0)) * 2.0;
    H = normalize(Ln + V);
    col += specCol * WARM_COL * att * pow(max(dot(N, H), 0.0), 140.0 * gloss + 16.0) * (1.3 + 1.5 * metal) * gloss * 2.4;
    L = BASE_POS - v_pos; d2 = dot(L, L); Ln = L * inversesqrt(d2);
    att = 1.0 / (1.0 + d2 * 0.090);
    col += diffCol * BASE_COL * att * (0.25 + 0.85 * max(dot(N, Ln), 0.0)) * 1.9;
    L = COOL_POS - v_pos; d2 = dot(L, L); Ln = L * inversesqrt(d2);
    att = 1.0 / (1.0 + d2 * 0.050);
    col += diffCol * COOL_COL * att * (0.25 + 0.85 * max(dot(N, Ln), 0.0)) * 1.5;

    float fres = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 4.0);
    col += specCol * fres * 0.26 * gloss;
    float fog = fog_amount(v_pos, eye, 0.0082);
    col = mix(col, FOG_COLOR, clamp(fog, 0.0, 0.90));
    fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"""

# ---------------------------------------------------------------------------
# Gold garland ribbons
# ---------------------------------------------------------------------------
RIBBON_FS = HDR + COMMON + """
in vec3 v_pos;
in vec3 v_nrm;
in vec2 v_uv;
out vec4 fragColor;
uniform vec3 eye;
uniform float time;
uniform float clip_y;

void main() {
    if (v_pos.y < clip_y) discard;
    vec3 V = normalize(eye - v_pos);
    vec3 N = normalize(v_nrm);
    if (dot(N, V) < 0.0) N = -N;
    float v = v_uv.y * 2.0 - 1.0;
    float chev = abs(fract(v_uv.x * 0.5 + abs(v) * 0.42) - 0.5) * 2.0;
    float ridge = smoothstep(0.30, 0.82, chev);
    vec3 base = mix(vec3(0.40, 0.21, 0.035), vec3(1.0, 0.72, 0.24), 0.30 + 0.70 * ridge);
    vec3 specCol = mix(vec3(1.0, 0.80, 0.42), base, 0.45);

    vec3 col = base * mix(AMB_GND, AMB_SKY, N.y * 0.5 + 0.5) * 0.95;
    col += base * KEY_COLOR * (0.22 + 0.60 * max(dot(N, KEY_DIR), 0.0)) * 0.85;
    vec3 H = normalize(KEY_DIR + V);
    col += specCol * KEY_COLOR * pow(max(dot(N, H), 0.0), 210.0) * 2.2;

    vec3 L = WARM_POS - v_pos; float d2 = dot(L, L); vec3 Ln = L * inversesqrt(d2);
    float att = 1.0 / (1.0 + d2 * 0.060);
    col += base * WARM_COL * att * (0.30 + 0.60 * max(dot(N, Ln), 0.0)) * 1.45;
    H = normalize(Ln + V);
    col += specCol * WARM_COL * att * pow(max(dot(N, H), 0.0), 150.0) * 3.0 * (0.55 + 0.75 * ridge);
    L = BASE_POS - v_pos; d2 = dot(L, L); Ln = L * inversesqrt(d2);
    att = 1.0 / (1.0 + d2 * 0.090);
    H = normalize(Ln + V);
    col += specCol * BASE_COL * att * pow(max(dot(N, H), 0.0), 150.0) * 2.4;
    L = COOL_POS - v_pos; d2 = dot(L, L); Ln = L * inversesqrt(d2);
    att = 1.0 / (1.0 + d2 * 0.050);
    H = normalize(Ln + V);
    col += specCol * COOL_COL * att * pow(max(dot(N, H), 0.0), 190.0) * 2.0;

    // embroidered sparkle along the ridges
    float gl = step(0.80, hash31(floor(v_pos * 34.0)));
    float tw = 0.5 + 0.5 * sin(time * 3.0 + dot(v_pos, vec3(21.0, 13.0, 17.0)));
    col += vec3(1.0, 0.82, 0.45) * gl * tw * ridge * 0.9;

    float fog = fog_amount(v_pos, eye, 0.0082);
    col = mix(col, FOG_COLOR, clamp(fog, 0.0, 0.88));
    fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"""

# ---------------------------------------------------------------------------
# Star topper
# ---------------------------------------------------------------------------
STAR_VS = HDR + """
in vec3 in_pos;
in vec3 in_normal;
uniform mat4 vp;
uniform vec3 star_pos;
uniform float star_rot;
out vec3 v_pos;
out vec3 v_nrm;
out vec3 v_local;
void main() {
    float c = cos(star_rot), s = sin(star_rot);
    vec3 p = vec3(in_pos.x * c + in_pos.z * s, in_pos.y, -in_pos.x * s + in_pos.z * c);
    v_local = in_pos;
    v_pos = p + star_pos;
    v_nrm = vec3(in_normal.x * c + in_normal.z * s, in_normal.y, -in_normal.x * s + in_normal.z * c);
    gl_Position = vp * vec4(v_pos, 1.0);
}
"""

STAR_FS = HDR + COMMON + """
in vec3 v_pos;
in vec3 v_nrm;
in vec3 v_local;
out vec4 fragColor;
uniform vec3 eye;
uniform float time;
uniform float clip_y;

void main() {
    if (v_pos.y < clip_y) discard;
    vec3 V = normalize(eye - v_pos);
    vec3 N = normalize(v_nrm);
    if (dot(N, V) < 0.0) N = -N;
    float r = clamp(length(v_local.xy) / 0.56, 0.0, 1.0);
    float pulse = 0.88 + 0.12 * sin(time * 2.4);
    float facet = 0.55 + 0.45 * pow(max(dot(N, normalize(vec3(0.31, 0.42, 0.85))), 0.0), 1.2);
    float rim = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 2.5);
    vec3 core = vec3(1.0, 0.965, 0.86);
    vec3 gold = vec3(1.0, 0.66, 0.22);
    vec3 c = mix(core, gold, smoothstep(0.12, 0.95, r));
    c *= (1.8 + 2.1 * facet) * pulse;
    c += vec3(1.0, 0.86, 0.55) * rim * 1.6 * pulse;
    fragColor = vec4(c, 1.0);
}
"""

# ---------------------------------------------------------------------------
# Emissive bulbs (small glass pearls on the tree)
# ---------------------------------------------------------------------------
BULB_VS = HDR + """
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_color;
in float in_phase;
uniform mat4 vp;
out vec3 v_pos;
out vec3 v_nrm;
out vec3 v_col;
out float v_phase;
void main() {
    v_pos = in_pos;
    v_nrm = in_normal;
    v_col = in_color;
    v_phase = in_phase;
    gl_Position = vp * vec4(in_pos, 1.0);
}
"""

BULB_FS = HDR + COMMON + """
in vec3 v_pos;
in vec3 v_nrm;
in vec3 v_col;
in float v_phase;
out vec4 fragColor;
uniform vec3 eye;
uniform float time;

void main() {
    vec3 V = normalize(eye - v_pos);
    vec3 N = normalize(v_nrm);
    float tw = 0.72 + 0.28 * sin(time * 2.7 + v_phase * 6.283 + v_pos.y * 0.8);
    float facing = 0.72 + 0.28 * max(dot(N, V), 0.0);
    vec3 c = mix(v_col, vec3(1.0), 0.30) * (3.4 + 2.2 * tw) * facing;
    fragColor = vec4(c, 1.0);
}
"""

GIFT_VS = HDR + """
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_color;
in float in_kind;
uniform mat4 vp;
out vec3 v_pos;
out vec3 v_nrm;
out vec3 v_col;
out float v_kind;
void main() {
    v_pos = in_pos;
    v_nrm = in_normal;
    v_col = in_color;
    v_kind = in_kind;
    gl_Position = vp * vec4(in_pos, 1.0);
}
"""

RIBBON_VS = HDR + """
in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;
uniform mat4 vp;
out vec3 v_pos;
out vec3 v_nrm;
out vec2 v_uv;
void main() {
    v_pos = in_pos;
    v_nrm = in_normal;
    v_uv = in_uv;
    gl_Position = vp * vec4(in_pos, 1.0);
}
"""

ICE_VS = HDR + """
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_tint;
in float in_rough;
uniform mat4 vp;
out vec3 v_pos;
out vec3 v_nrm;
out vec3 v_tint;
out float v_rough;
void main() {
    v_pos = in_pos;
    v_nrm = in_normal;
    v_tint = in_tint;
    v_rough = in_rough;
    gl_Position = vp * vec4(in_pos, 1.0);
}
"""

# ---------------------------------------------------------------------------
# Solid ice: pressure ridges, up-ended plates, crystal shards
# ---------------------------------------------------------------------------
ICE_FS = HDR + COMMON + """
in vec3 v_pos;
in vec3 v_nrm;
in vec3 v_tint;
in float v_rough;
out vec4 fragColor;
uniform vec3 eye;
uniform float time;
uniform float clip_y;

void main() {
    if (v_pos.y < clip_y) discard;
    vec3 V = normalize(eye - v_pos);
    vec3 N = normalize(v_nrm);
    if (dot(N, V) < 0.0) N = -N;
    float ndv = clamp(dot(N, V), 0.0, 1.0);
    float fres = pow(1.0 - ndv, 3.0);
    vec3 R = reflect(-V, N);
    vec3 env = mix(vec3(0.012, 0.026, 0.055), vec3(0.085, 0.165, 0.30), smoothstep(-0.25, 0.9, R.y));
    env += vec3(0.30, 0.45, 0.70) * pow(max(dot(R, KEY_DIR), 0.0), 6.0) * 0.30;
    float ndk = max(dot(N, KEY_DIR), 0.0);
    vec3 body = v_tint * (vec3(0.030, 0.075, 0.130) + KEY_COLOR * (0.12 + 0.40 * max(dot(N, KEY_DIR) * 0.5 + 0.5, 0.0))) * (0.50 + 0.50 * ndv);

    // light transmitted & scattered from the festive tree
    vec3 Lw = WARM_POS - v_pos; float dw2 = dot(Lw, Lw);
    float wAtt = 1.0 / (1.0 + dw2 * 0.040);
    vec3 Lwn = Lw * inversesqrt(max(dw2, 1e-4));
    float through = 0.35 + 0.65 * pow(clamp(dot(-V, -Lwn) * 0.5 + 0.5, 0.0, 1.0), 1.5);
    body += v_tint * vec3(1.0, 0.52, 0.20) * wAtt * through * 0.95;
    body += v_tint * vec3(0.14, 0.24, 0.40) * (1.0 - ndv) * 0.30;

    vec3 col = mix(body, env, 0.22 + fres * 0.55);
    // crisp crystal highlights
    vec3 H = normalize(KEY_DIR + V);
    float shin = mix(240.0, 70.0, clamp(v_rough, 0.0, 1.0));
    col += vec3(0.85, 0.93, 1.0) * pow(max(dot(N, H), 0.0), shin) * (1.9 - 1.0 * v_rough);
    col += v_tint * vec3(0.80, 0.55, 0.28) * wAtt * pow(max(dot(N, normalize(Lwn + V)), 0.0), 90.0) * 1.9;
    // rim light
    col += v_tint * vec3(0.36, 0.56, 0.82) * pow(1.0 - ndv, 4.0) * 0.70;

    // snow caught on upward crystal faces
    float sn = vnoise(v_pos.xz * 13.0 + v_pos.y * 9.0);
    float snow = smoothstep(0.64, 0.94, N.y + 0.10 * (sn - 0.5));
    vec3 snowC = vec3(0.50, 0.62, 0.80) * (mix(AMB_GND, AMB_SKY, 0.85) * 1.10 + KEY_COLOR * (0.22 + 0.85 * ndk));
    snowC += vec3(0.50, 0.62, 0.80) * WARM_COL * wAtt * 0.55;
    col = mix(col, snowC, snow * 0.65);

    float fog = fog_amount(v_pos, eye, 0.0075);
    col = mix(col, FOG_COLOR, clamp(fog, 0.0, 0.90));
    fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"""

# ---------------------------------------------------------------------------
# Additive billboards: glow halos, magic sparks, snowfall, fireworks
# ---------------------------------------------------------------------------
GLOW_VS = HDR + """
in vec2 corner;
in vec3 center;
in vec3 tint;
in float size;
in float phase;
in float kind;
uniform mat4 vp;
uniform vec3 cam_right;
uniform vec3 cam_up;
uniform float time;
out vec2 v_coord;
out vec3 v_color;
out float v_tw;
out float v_kind;
void main() {
    v_coord = corner;
    v_color = tint;
    v_kind = kind;
    float sp = (kind > 0.5 && kind < 1.5) ? 1.1 : ((kind > 1.5 && kind < 2.5) ? 1.6 : 2.7);
    v_tw = 0.78 + 0.22 * sin(time * sp + phase * 6.283 + center.x * 0.7);
    vec3 wp = center + (cam_right * corner.x + cam_up * corner.y) * size;
    gl_Position = vp * vec4(wp, 1.0);
}
"""

GLOW_FS = HDR + """
in vec2 v_coord;
in vec3 v_color;
in float v_tw;
in float v_kind;
out vec4 fragColor;
void main() {
    float r = length(v_coord);
    if (r > 1.0) discard;
    float rr = r * r;
    float a;
    if (v_kind > 0.5 && v_kind < 1.5) {
        // big star flare: hot core, long cross rays, soft diagonals
        float core = exp(-rr * 24.0) * 1.8;
        float halo = exp(-rr * 4.2) * 0.46;
        float rayH = exp(-abs(v_coord.y) * 46.0) * exp(-abs(v_coord.x) * 2.6);
        float rayV = exp(-abs(v_coord.x) * 46.0) * exp(-abs(v_coord.y) * 2.6);
        float ang = atan(v_coord.y, v_coord.x);
        float rayD = pow(abs(cos(2.0 * ang)), 36.0) * exp(-r * 3.4) * 0.50;
        a = (core + halo + rayH + rayV + rayD) * smoothstep(1.0, 0.55, r);
    } else if (v_kind > 1.5 && v_kind < 2.5) {
        a = (exp(-rr * 9.0) * 0.8 + exp(-rr * 46.0) * 0.9) * smoothstep(1.0, 0.6, r);
    } else {
        float halo = exp(-rr * 5.0) * 0.52 + exp(-rr * 26.0) * 0.88;
        float ray = exp(-abs(v_coord.y) * 26.0) * exp(-abs(v_coord.x) * 3.8) * 0.34
                  + exp(-abs(v_coord.x) * 26.0) * exp(-abs(v_coord.y) * 3.8) * 0.34;
        a = (halo + ray) * smoothstep(1.0, 0.55, r);
    }
    fragColor = vec4(v_color * a * v_tw, 1.0);
}
"""

MAGIC_VS = HDR + """
in vec2 corner;
in vec4 p0;
in vec4 p1;
in vec3 tint;
uniform mat4 vp;
uniform vec3 cam_right;
uniform vec3 cam_up;
uniform float time;
out vec2 v_coord;
out vec3 v_color;
out float v_alpha;
out float v_rot;
void main() {
    float life = fract(p0.x + time * p0.y);
    float base_y = 0.62 + life * 12.65;
    float tt = clamp((base_y - 0.62) / 10.25, 0.0, 1.0);
    float tr = 3.12 * pow(max(1.0 - tt, 0.0), 0.85) + 0.08;
    float ang = p0.x * 6.283 + life * 6.0 + time * p0.z + 0.5 * sin(time * 0.5 + p1.z * 9.0);
    float rad = tr * p0.w + p1.x * (0.30 + 0.70 * tt) + 0.12 * sin(time * 0.9 + p1.z * 20.0);
    vec3 center = vec3(cos(ang) * rad, base_y + 0.10 * sin(time * 1.1 + p1.z * 17.0), sin(ang) * rad);
    float edge = smoothstep(0.0, 0.06, life) * (1.0 - smoothstep(0.80, 1.0, life));
    float tw = 0.55 + 0.45 * sin(time * (1.4 + p1.z * 2.6) + p1.z * 37.0);
    float size = p1.y * (0.85 + 0.40 * tw) * 1.0;
    v_coord = corner;
    v_color = tint;
    v_alpha = edge * (0.42 + 0.58 * tw);
    v_rot = p1.z * 6.283 + time * 0.55;
    gl_Position = vp * vec4(center + (cam_right * corner.x + cam_up * corner.y) * size, 1.0);
}
"""

MAGIC_FS = HDR + """
in vec2 v_coord;
in vec3 v_color;
in float v_alpha;
in float v_rot;
out vec4 fragColor;
void main() {
    float r = length(v_coord);
    if (r > 1.0) discard;
    float ca = cos(v_rot), sa = sin(v_rot);
    vec2 q = vec2(ca * v_coord.x - sa * v_coord.y, sa * v_coord.x + ca * v_coord.y);
    float orb = exp(-r * r * 11.0) * 0.62;
    float core = exp(-r * r * 52.0) * 0.95;
    float cross = (exp(-abs(q.x) * 16.0) * exp(-abs(q.y) * 34.0)
                 + exp(-abs(q.y) * 16.0) * exp(-abs(q.x) * 34.0)) * 0.72;
    float a = (orb + core + cross) * smoothstep(1.0, 0.65, r) * v_alpha;
    fragColor = vec4(v_color * a * 1.15, 1.0);
}
"""

SNOWFALL_VS = HDR + """
in vec2 corner;
in vec4 base;
in vec4 misc;
uniform mat4 vp;
uniform vec3 eye;
uniform vec3 cam_right;
uniform vec3 cam_up;
uniform float time;
out vec2 v_coord;
out float v_fade;
out float v_tw;
out float v_bright;
void main() {
    float y = mod(base.y - time * misc.x * 1.15, 18.0);
    float x = mod(base.x + time * 0.42 + sin(time * 0.6 + misc.z * 6.283 + base.z * 0.4) * misc.y + 28.0, 56.0) - 28.0;
    float z = mod(base.z + 0.35 * cos(time * 0.4 + misc.z * 4.0), 52.0) - 24.0;
    vec3 p = vec3(x, y, z);
    float dist = length(eye - p);
    float eff = misc.w * clamp(dist * 0.16, 0.65, 2.2);
    vec3 wp = p + (cam_right * corner.x + cam_up * corner.y) * eff;
    v_coord = corner;
    v_fade = smoothstep(0.8, 2.4, dist) * smoothstep(0.0, 1.0, y) * (1.0 - smoothstep(16.8, 18.0, y));
    v_tw = 0.76 + 0.24 * sin(time * 2.2 + misc.z * 30.0 + base.z);
    v_bright = base.w;
    gl_Position = vp * vec4(wp, 1.0);
}
"""

SNOWFALL_FS = HDR + """
in vec2 v_coord;
in float v_fade;
in float v_tw;
in float v_bright;
out vec4 fragColor;
void main() {
    float r = length(v_coord);
    if (r > 1.0) discard;
    float d = r * r;
    float soft = exp(-d * 4.6) * smoothstep(1.0, 0.55, r);
    float core = exp(-d * 20.0) * 0.10;
    float a = (soft * 0.60 + core) * v_fade * v_tw * v_bright;
    vec3 c = mix(vec3(0.60, 0.76, 1.0), vec3(0.94, 0.96, 1.0), 0.35);
    fragColor = vec4(c * a * 0.46, 1.0);
}
"""

FIREWORKS_VS = HDR + """
in vec2 corner;
in vec3 center;
in vec3 col_a;
in vec3 col_b;
in vec3 timing;
in vec4 direction;
in float seed;
uniform mat4 vp;
uniform vec3 cam_right;
uniform vec3 cam_up;
uniform float time;
out vec2 v_coord;
out vec3 v_color;
out float v_bright;
void main() {
    float tau = mod(time + timing.x, timing.y);
    float t = tau / timing.z;
    float drag = (1.0 - exp(-tau * 2.6)) / 2.6 * 2.35;
    vec3 p = center + normalize(direction.xyz) * direction.w * drag;
    p.y += -0.62 * tau * tau + 0.22 * tau;
    float fade = smoothstep(0.0, 0.05, tau) * (1.0 - smoothstep(0.55, 1.0, t));
    float size = mix(0.17, 0.07, clamp(t, 0.0, 1.0)) * (0.75 + 0.5 * seed);
    float tw = 0.55 + 0.45 * sin(time * 34.0 + seed * 50.0);
    v_coord = corner;
    v_color = mix(col_a, col_b, seed);
    v_bright = (tau < timing.z ? 1.0 : 0.0) * fade * tw * 2.3;
    vec3 wp = p + (cam_right * corner.x + cam_up * corner.y) * size * 1.9;
    gl_Position = vp * vec4(wp, 1.0);
    if (v_bright <= 1e-4) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
}
"""

FIREWORKS_FS = HDR + """
in vec2 v_coord;
in vec3 v_color;
in float v_bright;
out vec4 fragColor;
void main() {
    float r = length(v_coord);
    if (r > 1.0) discard;
    float d = r * r;
    float core = exp(-d * 15.0);
    float cross = (exp(-abs(v_coord.x) * 13.0) * exp(-abs(v_coord.y) * 46.0)
                 + exp(-abs(v_coord.y) * 13.0) * exp(-abs(v_coord.x) * 46.0)) * 0.55;
    float a = (core + cross) * smoothstep(1.0, 0.55, r);
    fragColor = vec4(v_color * a * v_bright, 1.0);
}
"""

LASER_VS = HDR + """
in vec2 corner;
in vec3 origin;
in vec3 tint;
in vec4 motion;
in vec4 timing;
in float intensity;
uniform mat4 vp;
uniform vec3 eye;
uniform float time;
out vec2 v_uv;
out vec3 v_color;
out float v_intensity;
void main() {
    float az = motion.x + motion.y * sin(time * timing.x + timing.y);
    float el = motion.z + motion.w * sin(time * timing.x * 0.73 + timing.y * 1.7);
    vec3 dir = normalize(vec3(cos(el) * sin(az), sin(el), -cos(el) * cos(az)));
    float along = (corner.y + 1.0) * 0.5;
    vec3 p0 = origin;
    vec3 p1 = origin + dir * timing.z;
    vec3 p = mix(p0, p1, along);
    vec3 side = normalize(cross(dir, normalize(eye - p) + vec3(1e-5)));
    float w = timing.w * (0.32 + 1.35 * pow(along, 0.8));
    p += side * corner.x * w;
    v_uv = vec2(along, corner.x);
    v_color = tint;
    v_intensity = intensity;
    gl_Position = vp * vec4(p, 1.0);
}
"""

LASER_FS = HDR + """
in vec2 v_uv;
in vec3 v_color;
in float v_intensity;
out vec4 fragColor;
uniform float time;
void main() {
    float across = exp(-v_uv.y * v_uv.y * 9.0);
    float core = exp(-v_uv.y * v_uv.y * 70.0);
    float fade = smoothstep(0.0, 0.03, v_uv.x) * (1.0 - smoothstep(0.50, 1.0, v_uv.x));
    float shimmer = 0.82 + 0.18 * sin(v_uv.x * 80.0 - time * 9.0 + v_uv.y * 2.0);
    float a = (across * 0.50 + core * 1.8) * fade * shimmer * v_intensity;
    fragColor = vec4(v_color * a * 1.35, 1.0);
}
"""

# ---------------------------------------------------------------------------
# Frozen lake: mirror reflections, black ice, crack webs, frost, bubbles
# ---------------------------------------------------------------------------
LAKE_VS = HDR + """
in vec3 in_pos;
uniform mat4 vp;
uniform mat4 reflected_vp;
out vec3 v_pos;
out vec4 v_refl;
void main() {
    v_pos = in_pos;
    v_refl = reflected_vp * vec4(in_pos, 1.0);
    gl_Position = vp * vec4(in_pos, 1.0);
}
"""

LAKE_FS = HDR + COMMON + """
in vec3 v_pos;
in vec4 v_refl;
out vec4 fragColor;
uniform sampler2D reflection_tex;
uniform float time;
uniform vec3 eye;
uniform bool show_reflection;

vec2 hash22(vec2 p) {
    p = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));
    return fract(sin(p) * 43758.5453);
}
vec2 voronoi(vec2 x) {
    vec2 n = floor(x), f = fract(x);
    float f1 = 8.0, f2 = 8.0;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            vec2 g = vec2(float(i), float(j));
            vec2 o = hash22(n + g);
            vec2 r = g + o - f;
            float d = dot(r, r);
            if (d < f1) { f2 = f1; f1 = d; }
            else if (d < f2) { f2 = d; }
        }
    }
    return vec2(sqrt(f1), sqrt(f2));
}
float vline(float e, float w) {
    return 1.0 - smoothstep(w, w + fwidth(e) * 1.6 + 1e-4, e);
}

void main() {
    vec2 p = v_pos.xz;
    vec2 dc = vec2(p.x / 20.0, (p.y - 5.0) / 22.5);
    float a = atan(p.y - 5.0, p.x);
    float shore = (length(dc) - 1.0) * 20.0 + 1.6 * sin(3.0 * a + 0.6) + 0.9 * sin(5.0 * a - 1.1) + 0.5 * sin(9.0 * a + 0.3);
    if (shore > 2.2) discard;
    vec3 V = normalize(eye - v_pos);
    float cosT = clamp(V.y, 0.0, 1.0);
    float dist = length(eye - v_pos);

    // crack networks: angular plates with only fractured regions showing finer webs
    vec2 w = p + 0.34 * vec2(sin(p.y * 0.47 + 1.3), cos(p.x * 0.43 - 0.7))
               + 0.11 * vec2(sin(p.y * 1.6 + 2.1), cos(p.x * 1.5 + 0.4));
    float plateMask = smoothstep(0.26, 0.72, fbm(p * 0.19 + vec2(3.0, 8.0)));
    vec2 vb = voronoi(w * 0.33);
    float eBig = vb.y - vb.x;
    vec2 vm = voronoi(w * 1.05 + vec2(4.1, 8.3));
    float eMed = vm.y - vm.x;
    vec2 vf = voronoi(p * 3.1 + vec2(2.0, 5.0));
    float eFine = vf.y - vf.x;
    float crackBig = vline(eBig, 0.010) * smoothstep(0.18, 0.55, plateMask + 0.25);
    float crackMed = vline(eMed, 0.006) * smoothstep(0.34, 0.78, plateMask);
    float crackFine = vline(eFine, 0.014) * smoothstep(0.52, 0.86, plateMask) * 0.8;

    // frost, snow dust and hoarfrost rings around islets/shore
    float fn = fbm(p * 0.62 + vec2(4.0, -1.0));
    float streak = 0.5 + 0.5 * sin((p.x * 0.8 + p.y * 0.45) * 4.2 + fbm(p * 0.35 + 8.0) * 6.0);
    float shoreFrost = smoothstep(-1.8, 0.15, shore);
    float ris = length(p);
    float islandFrost = smoothstep(5.3, 3.85, ris);
    float bankFrost = smoothstep(4.9, 3.1, length(p - vec2(-9.4, -2.2))) + smoothstep(4.6, 2.9, length(p - vec2(9.8, 1.0)));
    float frostField = 0.55 * fn + 0.12 * streak + 0.50 * shoreFrost + 0.34 * islandFrost + 0.38 * bankFrost;
    float frost = smoothstep(0.58, 0.84, frostField);
    frost = clamp(frost + 0.16 * smoothstep(0.11, 0.0, eMed), 0.0, 1.0);

    // mirror sample with frozen distortion and frosty vertical smear
    vec2 base_uv = v_refl.xy / v_refl.w * 0.5 + 0.5;
    vec2 iceN = vec2(fbm(p * 0.9 + vec2(7.0, 1.0)) - 0.5, fbm(p * 0.9 + vec2(1.0, 9.0)) - 0.5);
    vec2 distort = iceN * (0.0035 + 0.010 * frost)
                 + (vec2(fbm(p * 3.1 + 5.0), fbm(p * 3.1 - 2.0)) - 0.5) * 0.0012;
    distort += vec2(0.0, 0.0012);
    vec2 ruv = base_uv + distort;
    vec3 refl = vec3(0.0);
    if (show_reflection) {
        float sp = 0.0009 + 0.0068 * frost + 0.0026 * smoothstep(0.2, 0.8, fn);
        refl  = texture(reflection_tex, clamp(ruv + vec2(0.0, -2.2 * sp), vec2(0.002), vec2(0.998))).rgb * 0.08;
        refl += texture(reflection_tex, clamp(ruv + vec2(0.0, -1.1 * sp), vec2(0.002), vec2(0.998))).rgb * 0.17;
        refl += texture(reflection_tex, clamp(ruv, vec2(0.002), vec2(0.998))).rgb * 0.50;
        refl += texture(reflection_tex, clamp(ruv + vec2(0.0, 1.1 * sp), vec2(0.002), vec2(0.998))).rgb * 0.17;
        refl += texture(reflection_tex, clamp(ruv + vec2(0.0, 2.2 * sp), vec2(0.002), vec2(0.998))).rgb * 0.08;
    } else {
        float ry = exp(-max(-shore, 0.0) * 0.06);
        refl = mix(vec3(0.018, 0.032, 0.062), vec3(0.055, 0.095, 0.180), ry);
        refl += vec3(0.30, 0.16, 0.06) * exp(-ris * 0.23) * 0.55;
    }
    refl *= vec3(0.86, 0.94, 1.04);

    // deep translucent ice body
    float deepN = fbm(p * 0.16 + vec2(1.0, 4.0));
    vec3 deep = mix(vec3(0.003, 0.012, 0.028), vec3(0.010, 0.042, 0.070), smoothstep(0.25, 0.75, deepN));
    deep += vec3(0.012, 0.042, 0.060) * smoothstep(6.0, 18.0, dist) * 0.35;
    float cur = pow(0.5 + 0.5 * sin(w.x * 0.9 + 1.8 * fbm(p * 0.3 + 2.0) + w.y * 0.6), 5.0);
    deep += vec3(0.008, 0.032, 0.046) * cur * 0.45;

    // clusters of tiny frozen bubbles under the surface
    vec2 vbu = voronoi(p * 2.9 + vec2(1.3, 7.7));
    float bmask = smoothstep(0.52, 0.78, fbm(p * 0.75 + 11.0));
    float cellSel = hash21(floor(p * 2.9 + vec2(1.3, 7.7)) + 3.0);
    float bubble = smoothstep(0.085, 0.012, vbu.x) * step(0.60, cellSel) * bmask;
    bubble += smoothstep(0.032, 0.008, vbu.x) * step(0.86, cellSel) * bmask * 0.8;
    vec3 bubbleCol = vec3(0.46, 0.72, 0.92) * bubble * (0.55 + 0.45 * sin(p.x * 17.0 + p.y * 13.0));

    // luminous cracks
    float flick = 0.74 + 0.26 * sin(time * 0.7 + p.x * 0.5 + p.y * 0.4);
    float maskMed = 0.35 + 0.65 * smoothstep(0.35, 0.68, fbm(p * 0.45 + 9.0));
    float maskFine = smoothstep(0.60, 0.88, fn + 0.25 * islandFrost);
    float crack = crackBig * 0.36 + crackMed * maskMed * 0.18 + crackFine * maskFine * 0.06;
    float glowBig = exp(-eBig * 46.0);
    float glowMed = exp(-eMed * 50.0) * maskMed * 0.45;
    vec3 crackCol = vec3(0.36, 0.56, 0.78);
    vec3 col = deep + bubbleCol * 0.8;
    col += crackCol * (crack * flick + glowBig * 0.022 + glowMed * 0.012) * (0.85 + 0.25 * deepN);
    col += crackCol * crackBig * vec3(1.0, 0.62, 0.26) * exp(-ris * 0.16) * 0.18;

    // frosted snow dust
    vec3 frostAlb = mix(vec3(0.28, 0.37, 0.54), vec3(0.56, 0.64, 0.78), 0.32 + 0.55 * fbm(p * 2.2 + 3.0));
    vec3 frostLit = frostAlb * (mix(AMB_GND, AMB_SKY, 0.85) * 1.1 + KEY_COLOR * (0.22 + 0.85 * 0.82));
    frostLit += frostAlb * WARM_COL * (1.0 / (1.0 + dot(WARM_POS - v_pos, WARM_POS - v_pos) * 0.045)) * 1.05;
    frostLit += frostAlb * COOL_COL * (1.0 / (1.0 + dot(COOL_POS - v_pos, COOL_POS - v_pos) * 0.040)) * 0.65;
    float fsp = step(0.984, hash21(floor(p * 82.0) + floor(V.xz * 3.0) * 0.4)) * (0.5 + 0.5 * sin(time * 3.1 + p.x * 40.0));
    frostLit += vec3(0.85, 0.93, 1.0) * fsp * 1.8 * frost;

    // reflection contribution: mirror-like at grazing angles, blurred by frost
    float graz = 1.0 - cosT;
    float reflectivity = mix(0.42, 0.95, smoothstep(0.10, 0.58, graz));
    reflectivity = clamp(reflectivity + 0.08 * frost, 0.0, 0.95) * (1.0 - 0.85 * frost);
    vec3 reflTint = mix(vec3(0.76, 0.88, 1.0), vec3(0.94, 0.97, 1.0), 0.35);
    col = col * (1.0 - 0.55 * frost) + refl * reflectivity * reflTint * (1.0 - frost * 0.80);
    col = mix(col, frostLit, frost * 0.76);

    // crisp glints of moonlight and festive glow on bare ice
    vec3 N0 = normalize(vec3(iceN.x * 0.38, 1.0, iceN.y * 0.38));
    col += vec3(0.65, 0.82, 1.0) * pow(max(dot(N0, normalize(KEY_DIR + V)), 0.0), 240.0) * 1.8 * (1.0 - frost);
    col += vec3(1.0, 0.62, 0.28) * pow(max(dot(N0, normalize(normalize(WARM_POS - v_pos) + V)), 0.0), 170.0) * 0.85 * (1.0 - frost) * exp(-ris * 0.12);

    // snow lip blending beneath the terrain shore
    float snowEdge = smoothstep(-1.0, 0.15, shore);
    vec3 lip = vec3(0.62, 0.74, 0.92) * (mix(AMB_GND, AMB_SKY, 0.9) + KEY_COLOR * 0.55 + WARM_COL * 0.15);
    col = mix(col, lip, snowEdge * 0.92);

    float fog = 1.0 - exp(-pow(dist * 0.0065, 1.55));
    col = mix(col, FOG_COLOR, clamp(fog, 0.0, 0.90));
    fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"""

# ---------------------------------------------------------------------------
# HDR bloom & final filmic composite
# ---------------------------------------------------------------------------
BRIGHT_FS = HDR + """
in vec2 uv;
out vec4 fragColor;
uniform sampler2D scene;
uniform float threshold;
void main() {
    vec3 c = texture(scene, uv).rgb;
    float lum = max(c.r, max(c.g, c.b));
    float knee = threshold * 0.5;
    float soft = clamp(lum - threshold + knee, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee + 1e-4);
    float contrib = max(soft, lum - threshold) / max(lum, 1e-4);
    fragColor = vec4(min(c * contrib, vec3(24.0)), 1.0);
}
"""

BLUR_FS = HDR + """
in vec2 uv;
out vec4 fragColor;
uniform sampler2D tex;
uniform vec2 dir;
void main() {
    vec3 c = texture(tex, uv).rgb * 0.227027;
    c += (texture(tex, uv + dir * 1.0).rgb + texture(tex, uv - dir * 1.0).rgb) * 0.1945946;
    c += (texture(tex, uv + dir * 2.0).rgb + texture(tex, uv - dir * 2.0).rgb) * 0.1216216;
    c += (texture(tex, uv + dir * 3.0).rgb + texture(tex, uv - dir * 3.0).rgb) * 0.0540540;
    c += (texture(tex, uv + dir * 4.0).rgb + texture(tex, uv - dir * 4.0).rgb) * 0.0162162;
    fragColor = vec4(c, 1.0);
}
"""

COMPOSITE_FS = HDR + COMMON + """
in vec2 uv;
out vec4 fragColor;
uniform sampler2D scene;
uniform sampler2D b0, b1, b2, b3, b4;
uniform float exposure;
uniform float bloom_strength;
uniform float time;

vec3 aces(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec3 c = texture(scene, uv).rgb;
    vec3 bloom = texture(b0, uv).rgb * 0.46 + texture(b1, uv).rgb * 0.34 + texture(b2, uv).rgb * 0.26
               + texture(b3, uv).rgb * 0.19 + texture(b4, uv).rgb * 0.14;
    c += bloom * bloom_strength;
    c *= exposure;
    vec3 col = aces(c);
    col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));

    float l = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(l), col, 1.09);
    col = (col - 0.5) * 1.035 + 0.5;
    col += vec3(-0.012, 0.000, 0.018) * (1.0 - smoothstep(0.0, 0.45, l));
    col += vec3(0.014, 0.006, -0.008) * smoothstep(0.55, 1.0, l);

    vec2 q = uv - 0.5;
    col *= clamp(1.0 - dot(q, q) * 0.58, 0.0, 1.0);
    float gr = hash21(floor(uv * vec2(1920.0, 1080.0)) + floor(time * 24.0));
    col += (gr - 0.5) * 0.016;
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""


# ---------------------------------------------------------------------------
# Cats: procedural fur shading for the orange tabby and brown mackerel tabby
# ---------------------------------------------------------------------------
FUR_FS = HDR + COMMON + """
in vec3 v_pos;
in vec3 v_nrm;
in vec3 v_col;
in float v_kind;
out vec4 fragColor;
uniform vec3 eye;
uniform float time;
uniform float clip_y;

void main() {
    if (v_pos.y < clip_y) discard;
    vec3 V = normalize(eye - v_pos);
    vec3 N = normalize(v_nrm);
    if (dot(N, V) < 0.0) N = -N;
    int mat = int(v_kind + 0.5);
    vec3 alb = vec3(0.5);
    float gloss = 0.0;
    float fur = 0.0;
    if (mat <= 1) {
        fur = 1.0;
        float u = v_col.x;
        float v = v_col.y;
        float white = clamp(v_col.z, 0.0, 1.0);
        vec3 base, stripe, deep, whiteC;
        float freq;
        if (mat == 0) {
            base = vec3(0.74, 0.31, 0.075);
            stripe = vec3(0.34, 0.105, 0.020);
            deep = vec3(0.52, 0.18, 0.040);
            freq = 54.0;
        } else {
            base = vec3(0.29, 0.24, 0.19);
            stripe = vec3(0.030, 0.027, 0.024);
            deep = vec3(0.16, 0.125, 0.095);
            freq = 63.0;
        }
        whiteC = vec3(0.86, 0.83, 0.78);
        // wavy mackerel tabby bands with fuzzy, broken edges
        float warp = 0.95 * sin(v * 4.5 + u * 2.6) + 0.35 * sin(u * 15.0 + v * 9.0);
        float band = 0.5 + 0.5 * sin(u * freq + warp);
        float stripeMask = smoothstep(0.40, 0.72, band);
        float furNoise = vnoise(vec2(u * 180.0 + v * 41.0, v * 130.0 - u * 57.0));
        float strand = vnoise(vec2(u * 430.0, v * 285.0));
        stripeMask *= 0.65 + 0.35 * furNoise;
        alb = mix(base, stripe, stripeMask * 0.92);
        alb = mix(alb, deep, smoothstep(0.55, 0.95, furNoise) * 0.26);
        alb *= 0.80 + 0.30 * furNoise + 0.14 * strand;
        float wmask = smoothstep(0.34, 0.78, white + 0.10 * (furNoise - 0.5));
        alb = mix(alb, whiteC * (0.86 + 0.16 * strand), wmask);
    } else if (mat == 2) {
        alb = v_col;
        gloss = 1.0;
    } else {
        alb = v_col;
        gloss = 0.18;
    }
    vec3 Lw = WARM_POS - v_pos;
    float dw2 = dot(Lw, Lw);
    vec3 Lwn = Lw * inversesqrt(max(dw2, 1e-4));
    vec3 Lb = BASE_POS - v_pos;
    float db2 = dot(Lb, Lb);
    vec3 Lbn = Lb * inversesqrt(max(db2, 1e-4));
    vec3 Lc = COOL_POS - v_pos;
    float dc2 = dot(Lc, Lc);
    vec3 Lcn = Lc * inversesqrt(max(dc2, 1e-4));

    float wrap = mix(0.0, 0.48, fur);
    vec3 col = alb * mix(AMB_GND, AMB_SKY, N.y * 0.5 + 0.5) * 1.55;
    float ndk = clamp((dot(N, KEY_DIR) + wrap) / (1.0 + wrap), 0.0, 1.0);
    col += alb * KEY_COLOR * (0.28 + 1.18 * ndk);
    float ndw = clamp((dot(N, Lwn) + wrap) / (1.0 + wrap), 0.0, 1.0);
    col += alb * WARM_COL * (1.0 / (1.0 + dw2 * 0.045)) * (0.30 + 0.95 * ndw) * 1.65;
    float ndb = clamp((dot(N, Lbn) + wrap) / (1.0 + wrap), 0.0, 1.0);
    col += alb * BASE_COL * (1.0 / (1.0 + db2 * 0.090)) * (0.30 + 0.95 * ndb) * 1.45;
    float ndc = clamp((dot(N, Lcn) + wrap) / (1.0 + wrap), 0.0, 1.0);
    col += alb * COOL_COL * (1.0 / (1.0 + dc2 * 0.050)) * (0.28 + 0.90 * ndc) * 1.10;

    // soft velvet rim for fur, crisp highlights for eyes and baubles
    float fres = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 2.6);
    col += alb * vec3(0.20, 0.25, 0.36) * fres * (0.25 + 0.55 * fur);
    col += alb * vec3(0.09, 0.12, 0.19) * smoothstep(0.25, 0.95, N.y) * 0.30 * fur;
    if (gloss > 0.0) {
        vec3 Hk = normalize(KEY_DIR + V);
        col += vec3(1.0) * pow(max(dot(N, Hk), 0.0), mix(36.0, 190.0, gloss)) * gloss * 1.25;
        vec3 Hw = normalize(Lwn + V);
        col += WARM_COL * pow(max(dot(N, Hw), 0.0), mix(30.0, 120.0, gloss)) * gloss * (1.0 / (1.0 + dw2 * 0.04)) * 0.9;
    }
    float fog = fog_amount(v_pos, eye, 0.0082);
    col = mix(col, FOG_COLOR, clamp(fog, 0.0, 0.90));
    fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"""


# ---------------------------------------------------------------------------
# Merged programs: compile only three GL programs to keep startup fast.
#   surface   - snow, foliage, ornaments, gifts, ribbons, star, bulbs, ice, lake, fur
#   particles - glow halos, magic sparks, snowfall, fireworks, lasers
#   screen    - sky, bright-pass, blur, final composite
# ---------------------------------------------------------------------------
def _fs_parts(src):
    rest = src[len(HDR + COMMON):] if src.startswith(HDR + COMMON) else src[len(HDR):]
    pre, main_body = rest.split("void main() {", 1)
    helpers = []
    for line in pre.splitlines():
        text = line.strip()
        if not text or text.startswith(("in ", "out ", "uniform ")):
            continue
        helpers.append(line)
    return "\n".join(helpers), main_body.rsplit("}", 1)[0]


SURFACE_VS = HDR + """
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_color;
in float in_frost;
in float in_part;
in vec3 in_center;
in float in_radius;
in float in_seed;
in float in_style;
in float in_kind;
in vec2 in_uv;
in vec3 in_tint;
in float in_rough;
in float in_phase;
uniform mat4 vp;
uniform mat4 reflected_vp;
uniform vec3 star_pos;
uniform float star_rot;
uniform int mesh_mode;

out vec3 v_pos;
out vec3 v_nrm;
out vec3 v_col;
out vec3 v_local;
out vec2 v_uv;
out vec4 v_refl;
out float v_frost;
out float v_part;
out float v_seed;
out float v_style;
out float v_kind;
out vec3 v_tint;
out float v_rough;
out float v_phase;

void main() {
    v_pos = in_pos;
    v_nrm = in_normal;
    v_col = vec3(0.0);
    v_local = vec3(0.0);
    v_uv = vec2(0.0);
    v_refl = vec4(0.0);
    v_frost = 0.0;
    v_part = 0.0;
    v_seed = 0.0;
    v_style = 0.0;
    v_kind = 0.0;
    v_tint = vec3(1.0);
    v_rough = 0.0;
    v_phase = 0.0;
    if (mesh_mode == 1) {
        v_col = in_color;
        v_frost = in_frost;
    } else if (mesh_mode == 2) {
        v_pos = in_center + in_pos * in_radius;
        v_col = in_color;
        v_local = in_pos;
        v_part = in_part;
        v_seed = in_seed;
        v_style = in_style;
    } else if (mesh_mode == 3) {
        v_col = in_color;
        v_kind = in_kind;
    } else if (mesh_mode == 4) {
        v_uv = in_uv;
    } else if (mesh_mode == 5) {
        float c = cos(star_rot), s = sin(star_rot);
        vec3 p = vec3(in_pos.x * c + in_pos.z * s, in_pos.y, -in_pos.x * s + in_pos.z * c);
        v_local = in_pos;
        v_pos = p + star_pos;
        v_nrm = vec3(in_normal.x * c + in_normal.z * s, in_normal.y, -in_normal.x * s + in_normal.z * c);
    } else if (mesh_mode == 6) {
        v_col = in_color;
        v_phase = in_phase;
    } else if (mesh_mode == 7) {
        v_tint = in_tint;
        v_rough = in_rough;
    } else if (mesh_mode == 8) {
        v_refl = reflected_vp * vec4(in_pos, 1.0);
    } else if (mesh_mode == 9) {
        v_col = in_color;
        v_kind = in_kind;
    }
    gl_Position = vp * vec4(v_pos, 1.0);
}
"""

_SURFACE_MODES = [
    ("snow", SNOW_FS),
    ("foliage", FOLIAGE_FS),
    ("ornament", ORNAMENT_FS),
    ("gift", GIFT_FS),
    ("ribbon", RIBBON_FS),
    ("star", STAR_FS),
    ("bulb", BULB_FS),
    ("ice", ICE_FS),
    ("lake", LAKE_FS),
    ("fur", FUR_FS),
]
_shelpers, _sbodies = [], {}
for _i, (_name, _src) in enumerate(_SURFACE_MODES):
    _helper, _body = _fs_parts(_src)
    if _helper.strip():
        _shelpers.append(_helper)
    _sbodies[_name] = _body

SURFACE_FS = (HDR + COMMON + """
in vec3 v_pos;
in vec3 v_nrm;
in vec3 v_col;
in vec3 v_local;
in vec2 v_uv;
in vec4 v_refl;
in float v_frost;
in float v_part;
in float v_seed;
in float v_style;
in float v_kind;
in vec3 v_tint;
in float v_rough;
in float v_phase;
out vec4 fragColor;
uniform vec3 eye;
uniform float time;
uniform float clip_y;
uniform int snow_mode;
uniform int mesh_mode;
uniform sampler2D reflection_tex;
uniform bool show_reflection;
""" + "\n".join(_shelpers) + "\nvoid main() {\n"
    + "".join(
        f"    {'if' if i == 0 else 'else if'} (mesh_mode == {i}) {{\n{_sbodies[name]}\n    }}\n"
        for i, (name, _src) in enumerate(_SURFACE_MODES)
    ) + "}\n")


PARTICLE_VS = HDR + """
in vec2 corner;
in vec3 center;
in vec3 tint;
in float size;
in float phase;
in float kind;
in vec4 p0;
in vec4 p1;
in vec3 col_a;
in vec3 col_b;
in vec3 timing;
in vec4 direction;
in vec4 motion;
in vec4 laser_timing;
uniform mat4 vp;
uniform vec3 eye;
uniform vec3 cam_right;
uniform vec3 cam_up;
uniform float time;
uniform int part_mode;
out vec2 v_coord;
out vec3 v_color;
out float v_tw;
out float v_kind;
out float v_alpha;
out float v_rot;
out float v_fade;
out float v_bright;
out vec2 v_uv;
out float v_intensity;

void main() {
    v_coord = corner;
    v_color = vec3(0.0);
    v_tw = 1.0;
    v_kind = 0.0;
    v_alpha = 1.0;
    v_rot = 0.0;
    v_fade = 1.0;
    v_bright = 0.0;
    v_uv = vec2(0.0);
    v_intensity = 0.0;
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    if (part_mode == 0) {
        v_color = tint;
        v_kind = kind;
        float sp = (kind > 0.5 && kind < 1.5) ? 1.1 : ((kind > 1.5 && kind < 2.5) ? 1.6 : 2.7);
        v_tw = 0.78 + 0.22 * sin(time * sp + phase * 6.283 + center.x * 0.7);
        vec3 wp = center + (cam_right * corner.x + cam_up * corner.y) * size;
        gl_Position = vp * vec4(wp, 1.0);
    } else if (part_mode == 1) {
        float life = fract(p0.x + time * p0.y);
        float base_y = 0.62 + life * 12.65;
        float tt = clamp((base_y - 0.62) / 10.25, 0.0, 1.0);
        float tr = 3.12 * pow(max(1.0 - tt, 0.0), 0.85) + 0.08;
        float ang = p0.x * 6.283 + life * 6.0 + time * p0.z + 0.5 * sin(time * 0.5 + p1.z * 9.0);
        float rad = tr * p0.w + p1.x * (0.30 + 0.70 * tt) + 0.12 * sin(time * 0.9 + p1.z * 20.0);
        vec3 cpos = vec3(cos(ang) * rad, base_y + 0.10 * sin(time * 1.1 + p1.z * 17.0), sin(ang) * rad);
        float edge = smoothstep(0.0, 0.06, life) * (1.0 - smoothstep(0.80, 1.0, life));
        float tw = 0.55 + 0.45 * sin(time * (1.4 + p1.z * 2.6) + p1.z * 37.0);
        float msize = p1.y * (0.85 + 0.40 * tw);
        v_coord = corner;
        v_color = tint;
        v_alpha = edge * (0.42 + 0.58 * tw);
        v_rot = p1.z * 6.283 + time * 0.55;
        gl_Position = vp * vec4(cpos + (cam_right * corner.x + cam_up * corner.y) * msize, 1.0);
    } else if (part_mode == 2) {
        float y = mod(p0.y - time * p1.x * 1.15, 18.0);
        float x = mod(p0.x + time * 0.42 + sin(time * 0.6 + p1.z * 6.283 + p0.z * 0.4) * p1.y + 28.0, 56.0) - 28.0;
        float z = mod(p0.z + 0.35 * cos(time * 0.4 + p1.z * 4.0), 52.0) - 24.0;
        vec3 p = vec3(x, y, z);
        float dist = length(eye - p);
        float eff = p1.w * clamp(dist * 0.16, 0.65, 2.2);
        vec3 wp = p + (cam_right * corner.x + cam_up * corner.y) * eff;
        v_coord = corner;
        v_fade = smoothstep(0.8, 2.4, dist) * smoothstep(0.0, 1.0, y) * (1.0 - smoothstep(16.8, 18.0, y));
        v_tw = 0.76 + 0.24 * sin(time * 2.2 + p1.z * 30.0 + p0.z);
        v_bright = p0.w;
        gl_Position = vp * vec4(wp, 1.0);
    } else if (part_mode == 3) {
        float tau = mod(time + timing.x, timing.y);
        float t = tau / timing.z;
        float drag = (1.0 - exp(-tau * 2.6)) / 2.6 * 2.35;
        vec3 p = center + normalize(direction.xyz) * direction.w * drag;
        p.y += -0.62 * tau * tau + 0.22 * tau;
        float fade = smoothstep(0.0, 0.05, tau) * (1.0 - smoothstep(0.55, 1.0, t));
        float fsize = mix(0.17, 0.07, clamp(t, 0.0, 1.0)) * (0.75 + 0.5 * size);
        float tw = 0.55 + 0.45 * sin(time * 34.0 + size * 50.0);
        v_coord = corner;
        v_color = mix(col_a, col_b, size);
        v_bright = (tau < timing.z ? 1.0 : 0.0) * fade * tw * 2.3;
        vec3 wp = p + (cam_right * corner.x + cam_up * corner.y) * fsize * 1.9;
        gl_Position = vp * vec4(wp, 1.0);
        if (v_bright <= 1e-4) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    } else if (part_mode == 4) {
        float az = motion.x + motion.y * sin(time * laser_timing.x + laser_timing.y);
        float el = motion.z + motion.w * sin(time * laser_timing.x * 0.73 + laser_timing.y * 1.7);
        vec3 dir = normalize(vec3(cos(el) * sin(az), sin(el), -cos(el) * cos(az)));
        float along = (corner.y + 1.0) * 0.5;
        vec3 lp0 = center;
        vec3 lp1 = center + dir * laser_timing.z;
        vec3 p = mix(lp0, lp1, along);
        vec3 side = normalize(cross(dir, normalize(eye - p) + vec3(1e-5)));
        float w = laser_timing.w * (0.32 + 1.35 * pow(along, 0.8));
        p += side * corner.x * w;
        v_uv = vec2(along, corner.x);
        v_color = tint;
        v_intensity = phase;
        gl_Position = vp * vec4(p, 1.0);
    }
}
"""

_PARTICLE_MODES = [
    ("glow", GLOW_FS),
    ("magic", MAGIC_FS),
    ("snowfall", SNOWFALL_FS),
    ("fireworks", FIREWORKS_FS),
    ("laser", LASER_FS),
]
_pbodies = {}
for _name, _src in _PARTICLE_MODES:
    _h, _b = _fs_parts(_src)
    _pbodies[_name] = _b

PARTICLE_FS = (HDR + """
in vec2 v_coord;
in vec3 v_color;
in float v_tw;
in float v_kind;
in float v_alpha;
in float v_rot;
in float v_fade;
in float v_bright;
in vec2 v_uv;
in float v_intensity;
out vec4 fragColor;
uniform float time;
uniform int part_mode;
void main() {
""" + "".join(
    f"    {'if' if i == 0 else 'else if'} (part_mode == {i}) {{\n{_pbodies[name]}\n    }}\n"
    for i, (name, _src) in enumerate(_PARTICLE_MODES)
) + "}\n")


SCREEN_FS = (HDR + COMMON + """
in vec2 uv;
out vec4 fragColor;
uniform mat4 inv_vp;
uniform vec3 eye;
uniform float time;
uniform bool show_stars, show_galaxy, show_moon, show_aurora;
uniform sampler2D scene;
uniform sampler2D tex;
uniform sampler2D b0, b1, b2, b3, b4;
uniform float threshold;
uniform vec2 dir;
uniform float exposure;
uniform float bloom_strength;
uniform int pass_mode;
""" + "\n".join(
    _fs_parts(_src)[0] for _src in (SKY_FS, BRIGHT_FS, BLUR_FS, COMPOSITE_FS) if _fs_parts(_src)[0].strip()
) + "\nvoid main() {\n"
    + "".join(
        f"    {'if' if i == 0 else 'else if'} (pass_mode == {i}) {{\n{_fs_parts(_src)[1]}\n    }}\n"
        for i, _src in enumerate((SKY_FS, BRIGHT_FS, BLUR_FS, COMPOSITE_FS))
    ) + "}\n")
