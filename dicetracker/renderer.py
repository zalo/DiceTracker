"""Fast headless GPU rasteriser for dice-on-desk scenes (moderngl / EGL).

Forward shading with one shadow-mapped key light, two fill lights, hemisphere ambient, a
procedural environment for reflections, procedural table materials, contact AO, accumulation
motion blur and a camera post-process (exposure, white balance, blur, vignette, noise).
All geometry is drawn from triangle soups produced by blender_build_assets.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import moderngl
import numpy as np
from PIL import Image

ASSETS = Path(__file__).resolve().parent.parent / "assets"
MAX_DICE = 16

COMMON_GLSL = """
float hash13(vec3 p){ p = fract(p*0.1031); p += dot(p, p.zyx+31.32); return fract((p.x+p.y)*p.z); }
float vnoise(vec3 p){
    vec3 i = floor(p), f = fract(p); f = f*f*(3.0-2.0*f);
    float a = mix(mix(mix(hash13(i), hash13(i+vec3(1,0,0)), f.x), mix(hash13(i+vec3(0,1,0)), hash13(i+vec3(1,1,0)), f.x), f.y),
                  mix(mix(hash13(i+vec3(0,0,1)), hash13(i+vec3(1,0,1)), f.x), mix(hash13(i+vec3(0,1,1)), hash13(i+vec3(1,1,1)), f.x), f.y), f.z);
    return a;
}
float fbm(vec3 p){ float s=0.0, a=0.5; for(int i=0;i<4;i++){ s += a*vnoise(p); p = p*2.03+7.1; a*=0.5; } return s; }
"""

MESH_VS = """
#version 330
uniform mat4 u_model; uniform mat4 u_viewproj; uniform mat4 u_lightvp;
in vec3 in_pos; in vec3 in_normal; in vec2 in_uv; in vec3 in_color;
out vec3 v_wpos; out vec3 v_opos; out vec3 v_normal; out vec2 v_uv; out vec3 v_color; out vec4 v_lpos; out float v_viewz;
void main(){
    vec4 w = u_model * vec4(in_pos, 1.0);
    v_wpos = w.xyz; v_opos = in_pos; v_normal = mat3(u_model) * in_normal; v_uv = in_uv; v_color = in_color;
    v_lpos = u_lightvp * w;
    gl_Position = u_viewproj * w;
    v_viewz = gl_Position.w;
}
"""

MESH_FS = "#version 330\n" + COMMON_GLSL + """
uniform int u_mode;            // 0 vertex colour, 1 die, 2 table procedural / PBR, 3 textured quad
uniform vec3 u_campos;
// lights: shadow-casting key + image-based environment (SH9 diffuse, prefiltered equirect specular) + fills
uniform vec3 u_keyvec; uniform int u_keypoint; uniform vec3 u_keycol; uniform float u_shadow_soft; uniform float u_shadow_strength;
uniform vec3 u_fillpos[2]; uniform vec3 u_fillcol[2];
uniform vec3 u_sh[9]; uniform sampler2D u_env; uniform float u_envyaw; uniform float u_envscale;
uniform sampler2D u_shadowmap; uniform float u_lightsize;
uniform int u_ndice; uniform vec4 u_dicepos[16]; uniform vec3 u_dicecol[16];
uniform vec3 u_tint; uniform float u_rough; uniform float u_metal; uniform float u_spec;
// die
uniform sampler2D u_atlas; uniform vec3 u_bodyA; uniform vec3 u_bodyB; uniform vec3 u_ink; uniform int u_pattern;
uniform float u_pfreq; uniform float u_transl; uniform float u_seed; uniform float u_inkgloss; uniform float u_pipdepth;
// table
uniform int u_tmode; uniform vec3 u_tcolA; uniform vec3 u_tcolB; uniform float u_tscale; uniform float u_tangle;
uniform sampler2D u_tex; uniform float u_texscale;
uniform sampler2D u_palb; uniform sampler2D u_pnor; uniform sampler2D u_prough;
in vec3 v_wpos; in vec3 v_opos; in vec3 v_normal; in vec2 v_uv; in vec3 v_color; in vec4 v_lpos; in float v_viewz;
out vec4 f_color;

float u_metal_detail(){ return u_inkgloss; }   // props reuse this uniform as detail strength
vec3 rotz(vec3 d, float a){ float c=cos(a), s=sin(a); return vec3(c*d.x - s*d.y, s*d.x + c*d.y, d.z); }
vec3 env_spec(vec3 d, float rough){
    vec3 e = rotz(d, u_envyaw);
    vec2 uv = vec2(atan(e.y, e.x)/6.2831853, acos(clamp(e.z,-1.0,1.0))/3.14159265);
    return textureLod(u_env, uv, rough*7.5).rgb * u_envscale;
}
vec3 env_diff(vec3 n){
    vec3 e = rotz(n, u_envyaw); float x=e.x, y=e.y, z=e.z;
    vec3 c = u_sh[0]*0.282095 + u_sh[1]*0.488603*y + u_sh[2]*0.488603*z + u_sh[3]*0.488603*x + u_sh[4]*1.092548*x*y
           + u_sh[5]*1.092548*y*z + u_sh[6]*0.315392*(3.0*z*z-1.0) + u_sh[7]*1.092548*x*z + u_sh[8]*0.546274*(x*x-y*y);
    return max(c, vec3(0.0)) * u_envscale;
}
float shadow(vec3 N, vec3 L){
    vec3 p = v_lpos.xyz / v_lpos.w * 0.5 + 0.5;
    if(p.x<0.0||p.x>1.0||p.y<0.0||p.y>1.0||p.z>1.0) return 1.0;
    float bias = 0.0004 + 0.0015*(1.0-max(dot(N,L),0.0));
    float rot = 6.2831*hash13(vec3(gl_FragCoord.xy, 7.0));
    // blocker search -> penumbra width grows with the receiver-blocker distance (contact hardening)
    float zb = 0.0, nb = 0.0; float sr = u_lightsize*14.0/2048.0;
    for(int i=0;i<10;i++){
        float r = sqrt((float(i)+0.5)/10.0)*sr; float a = float(i)*2.39996 + rot;
        float z = texture(u_shadowmap, p.xy + vec2(cos(a),sin(a))*r).r;
        if(z < p.z - bias){ zb += z; nb += 1.0; }
    }
    if(nb < 0.5) return 1.0;
    zb /= nb;
    float pen = clamp((p.z - zb) * u_shadow_soft * 600.0, 0.6, 22.0) * u_lightsize / 2048.0;
    float s = 0.0;
    for(int i=0;i<20;i++){
        float r = sqrt((float(i)+0.5)/20.0)*pen; float a = float(i)*2.39996 + rot*1.7;
        s += step(p.z - bias, texture(u_shadowmap, p.xy + vec2(cos(a),sin(a))*r).r);
    }
    return mix(1.0, s/20.0, u_shadow_strength);
}
float ggx(float NoH, float a){ float a2=a*a; float d = NoH*NoH*(a2-1.0)+1.0; return a2/(3.14159*d*d+1e-6); }
vec3 srgb2lin(vec3 c){ return pow(c, vec3(2.2)); }

vec3 table_albedo(vec2 p, inout vec3 N, out float rough){
    float ca = cos(u_tangle), sa = sin(u_tangle);
    vec2 q = mat2(ca,-sa,sa,ca) * p * u_tscale;
    rough = u_rough;
    if(u_tmode==6){ // scanned PBR material
        vec3 a = srgb2lin(texture(u_palb, q).rgb) * u_tcolA;
        vec3 n = texture(u_pnor, q).xyz*2.0-1.0;
        vec2 nxy = mat2(ca,sa,-sa,ca) * n.xy;
        N = normalize(vec3(nxy*u_spec, n.z));
        rough = clamp(texture(u_prough, q).g * u_rough, 0.05, 1.0);
        return a;
    } else if(u_tmode==0){
        return mix(u_tcolA, u_tcolB, 0.35*fbm(vec3(q*6.0, u_seed)));
    } else if(u_tmode==1){
        float rings = fbm(vec3(q.x*1.5, q.y*14.0, u_seed));
        float g = fract(rings*8.0 + 0.6*fbm(vec3(q.x*2.0, q.y*60.0, 3.0+u_seed)));
        float grain = fbm(vec3(q.x*8.0, q.y*220.0, 9.0));
        float plank = step(0.985, fract(q.y*1.7 + 0.37)) ;
        rough = u_rough + 0.15*grain;
        return mix(u_tcolA, u_tcolB, 0.65*smoothstep(0.1,0.9,g) + 0.25*grain) * (1.0-0.5*plank);
    } else if(u_tmode==2){
        float w = 0.5+0.5*sin(q.x*900.0)*sin(q.y*900.0);
        float n = fbm(vec3(q*90.0, u_seed));
        rough = 0.95;
        return mix(u_tcolA, u_tcolB, 0.35*n + 0.15*w);
    } else if(u_tmode==3){
        return srgb2lin(texture(u_tex, q*u_texscale).rgb) * mix(vec3(1.0), u_tcolA*1.6, 0.35);
    } else if(u_tmode==4){
        vec2 c = floor(q*12.0); float k = mod(c.x+c.y, 2.0);
        vec2 f = fract(q*12.0); float grout = step(0.97, max(f.x,f.y));
        return mix(mix(u_tcolA, u_tcolB, k), vec3(0.2), grout) * (0.9+0.2*fbm(vec3(q*30.0,u_seed)));
    } else {
        float m = fbm(vec3(q*5.0, u_seed)); float v = abs(sin(q.x*9.0 + 6.0*m));
        rough = u_rough*0.6;
        return mix(u_tcolB, u_tcolA, smoothstep(0.0, 0.5, v)) * (0.85+0.3*m);
    }
}

void main(){
    vec3 N = normalize(v_normal);
    vec3 V = normalize(u_campos - v_wpos);
    if(dot(N,V) < 0.0) N = -N;
    vec3 albedo; float rough = u_rough; float metal = u_metal; float transl = 0.0; float spec = u_spec; float cav = 1.0;
    if(u_mode==0){
        // props: vertex colour modulated by a scanned material sampled tri-planarly (grain, weave, scuffs)
        vec3 w = abs(N); w = w*w; w /= (w.x+w.y+w.z);
        vec3 q = v_wpos * u_tscale;
        vec3 tx = texture(u_palb, q.yz).rgb*w.x + texture(u_palb, q.xz).rgb*w.y + texture(u_palb, q.xy).rgb*w.z;
        float tr = texture(u_prough, q.yz).g*w.x + texture(u_prough, q.xz).g*w.y + texture(u_prough, q.xy).g*w.z;
        float lum = dot(srgb2lin(tx), vec3(0.3,0.59,0.11));
        albedo = v_color * u_tint * mix(1.0, clamp(lum*3.0, 0.35, 1.6), u_metal_detail());
        rough = clamp(u_rough * mix(1.0, tr*1.6, 0.7), 0.08, 1.0);
    }
    else if(u_mode==1){
        vec2 mh = texture(u_atlas, v_uv).rg; float m = mh.r;
        // recessed pips / engraving: perturb the normal with the screen-space gradient of the height field
        float hh = -mh.g * u_pipdepth;
        vec3 dpdx = dFdx(v_wpos), dpdy = dFdy(v_wpos); float hx = dFdx(hh), hy = dFdy(hh);
        vec3 r1 = cross(dpdy, N), r2 = cross(N, dpdx); float det = dot(dpdx, r1);
        N = normalize(abs(det)*N - sign(det)*(hx*r1 + hy*r2));
        cav = 1.0 - 0.45*mh.g;
        vec3 body = u_bodyA;
        if(u_pattern==1){ float s = fbm(v_opos*u_pfreq + u_seed); body = mix(u_bodyA, u_bodyB, smoothstep(0.35,0.65, s + 0.25*sin(v_opos.x*u_pfreq*2.0 + 6.0*s))); }
        else if(u_pattern==2){ float s = vnoise(v_opos*u_pfreq*9.0 + u_seed); body = mix(u_bodyA, u_bodyB, step(0.72, s)); }
        else if(u_pattern==3){ body = mix(u_bodyA, u_bodyB, smoothstep(-1.0, 1.0, dot(v_opos, normalize(vec3(sin(u_seed), cos(u_seed), sin(u_seed*1.7)))) * u_pfreq*0.1)); }
        else if(u_pattern==4){ float s = vnoise(v_opos*u_pfreq*40.0 + u_seed); body = u_bodyA + u_bodyB*step(0.9, s)*1.5; }
        body *= 0.97 + 0.06*fbm(v_opos*250.0 + u_seed);            // faint moulding mottling
        albedo = mix(body, u_ink, m);
        rough = mix(u_rough * (0.9 + 0.2*fbm(v_opos*300.0)), u_inkgloss, m); metal = u_metal*(1.0-m); transl = u_transl*(1.0-m);
    }
    else if(u_mode==2){ albedo = table_albedo(v_wpos.xy, N, rough); if(u_tmode==6) spec = 1.0; }
    else { albedo = srgb2lin(texture(u_tex, v_uv).rgb) * u_tint; }

    float ao = cav;
    for(int i=0;i<u_ndice;i++){
        vec3 d = v_wpos - u_dicepos[i].xyz; float r = u_dicepos[i].w;
        float below = smoothstep(0.2*r, -0.9*r, d.z);
        float k = exp(-dot(d.xy,d.xy)/(1.1*r*r)) * below * smoothstep(2.5*r, 0.8*r, -d.z);
        ao *= 1.0 - 0.65*k;
    }

    vec3 L; float att = 1.0;
    if(u_keypoint==1){ vec3 d = u_keyvec - v_wpos; float dist = length(d); L = d/dist; att = 1.0/(1.0+ 2.0*dist*dist); }
    else L = u_keyvec;
    float sh = shadow(N, L);
    vec3 F0 = mix(vec3(0.04*spec), albedo, metal);
    vec3 diff = albedo*(1.0-metal);
    float NoV = max(dot(N,V), 1e-3);
    vec3 col = vec3(0.0);
    {
        float NoL = max(dot(N,L),0.0); vec3 H = normalize(L+V);
        float wrap = max((dot(N,L)+transl)/(1.0+transl), 0.0);
        vec3 F = F0 + (1.0-F0)*pow(1.0-max(dot(H,V),0.0),5.0);
        float a = max(rough*rough, 0.015);
        float D = ggx(max(dot(N,H),0.0), a);
        float G = 0.25/(mix(NoV,1.0,a)*mix(NoL,1.0,a)+1e-3);
        col += u_keycol*att*(mix(sh,1.0,0.5*transl)) * (diff*0.31831*mix(NoL,wrap,transl) + min(F*D*G, vec3(40.0))*NoL);
    }
    for(int i=0;i<2;i++){
        vec3 d = u_fillpos[i]-v_wpos; float dist=length(d); vec3 Lf=d/dist; float NoL=max(dot(N,Lf),0.0);
        vec3 H = normalize(Lf+V); float a = max(rough*rough,0.02);
        col += u_fillcol[i]/(1.0+2.0*dist*dist) * (diff*0.31831*NoL + F0*min(ggx(max(dot(N,H),0.0),a),40.0)*0.25*NoL);
    }
    // image-based ambient: SH irradiance + prefiltered reflection with the split-sum approximation
    vec3 amb = env_diff(N);
    col += diff*amb*ao;
    vec3 R = reflect(-V, N);
    vec4 c0 = vec4(-1.0,-0.0275,-0.572,0.022), c1 = vec4(1.0,0.0425,1.04,-0.04); vec4 rr = rough*c0+c1;
    float a004 = min(rr.x*rr.x, exp2(-9.28*NoV))*rr.x+rr.y; vec2 AB = vec2(-1.04,1.04)*a004+rr.zw;
    float specocc = mix(ao, 1.0, 0.35) * smoothstep(-0.25, 0.1, R.z + (u_mode==2 ? 0.3 : 0.0) + 0.6*(1.0-ao));
    vec3 refl = env_spec(R, rough);
    if(u_mode==2){   // dice mirrored in a glossy table: analytic ray / bounding-sphere hits
        for(int i=0;i<u_ndice;i++){
            vec3 oc = u_dicepos[i].xyz - v_wpos; float r = u_dicepos[i].w*0.8;
            float tca = dot(oc, R); float d2 = dot(oc,oc) - tca*tca;
            float hit = step(0.0, tca) * smoothstep(r*r*(1.0+3.0*rough), r*r*0.4, d2);
            float fade = exp(-tca*rough*60.0);
            refl = mix(refl, u_dicecol[i]*(amb+u_keycol*0.1*sh), hit*fade);
        }
    }
    col += refl * (F0*AB.x + AB.y) * specocc;
    // fake translucency: light carried through the body + tinted rim
    col += transl * albedo * (env_diff(-N)*0.5 + amb*0.35 + u_keycol*att*0.08*(0.4+0.6*pow(1.0-NoV,2.0)));
    f_color = vec4(col, v_viewz);
}
"""

DEPTH_VS = """
#version 330
uniform mat4 u_model; uniform mat4 u_viewproj;
in vec3 in_pos;
void main(){ gl_Position = u_viewproj * u_model * vec4(in_pos,1.0); }
"""
DEPTH_FS = """
#version 330
uniform float u_id; out vec4 f_color;
void main(){ f_color = vec4(u_id/255.0, 0.0, 0.0, 1.0); }
"""
QUAD_VS = """
#version 330
in vec2 in_pos; out vec2 v_uv;
void main(){ v_uv = in_pos*0.5+0.5; gl_Position = vec4(in_pos,0.0,1.0); }
"""
BG_FS = "#version 330\n" + """
uniform mat3 u_invrot; uniform vec4 u_k; uniform vec2 u_size; uniform sampler2D u_env; uniform float u_envyaw; uniform float u_envscale; uniform float u_bglod;
in vec2 v_uv; out vec4 f_color;
void main(){
    vec2 px = vec2(v_uv.x, 1.0-v_uv.y)*u_size;
    vec3 dc = vec3((px.x-u_k.z)/u_k.x, (px.y-u_k.w)/u_k.y, 1.0);
    vec3 d = normalize(u_invrot*dc);
    float c = cos(u_envyaw), s = sin(u_envyaw); vec3 e = vec3(c*d.x - s*d.y, s*d.x + c*d.y, d.z);
    vec2 uv = vec2(atan(e.y, e.x)/6.2831853, acos(clamp(e.z,-1.0,1.0))/3.14159265);
    f_color = vec4(textureLod(u_env, uv, u_bglod).rgb*u_envscale, 6.0);
}
"""
ACC_FS = """
#version 330
uniform sampler2D u_tex; uniform float u_w; in vec2 v_uv; out vec4 f_color;
void main(){ f_color = texture(u_tex, v_uv)*u_w; }
"""
POST_FS = "#version 330\n" + COMMON_GLSL + """
uniform sampler2D u_tex; uniform vec2 u_size; uniform float u_exposure; uniform vec3 u_wb; uniform float u_blur;
uniform float u_vignette; uniform float u_noise; uniform float u_seed; uniform float u_sat; uniform float u_gamma;
uniform float u_aperture; uniform float u_focus; uniform float u_maxcoc; uniform float u_aorad; uniform float u_aostr; uniform float u_fpx;
in vec2 v_uv; out vec4 f_color;
float coc_of(float z){ return max(u_blur, min(u_maxcoc, u_aperture*abs(1.0/u_focus - 1.0/max(z,0.02)))); }
void main(){
    vec2 uv = vec2(v_uv.x, 1.0-v_uv.y);   // flip so that read-back rows are top-first
    vec4 c4 = texture(u_tex, uv);
    // SSAO: for a plane 1/z is affine in screen space, so the mean of two opposite taps equals the centre;
    // surroundings that are nearer than that (creases, contact lines) occlude.
    float occ = 0.0; float wc = 1.0/c4.a; float rpx = clamp(u_aorad*u_fpx/c4.a, 2.0, 40.0);
    float arot = 6.2831*hash13(vec3(gl_FragCoord.xy, 11.0));
    for(int i=0;i<14;i++){
        float r = (0.2+0.8*float(i)/13.0)*rpx; float a = float(i)*2.39996 + arot; vec2 o = vec2(cos(a),sin(a))*r/u_size;
        float z1 = texture(u_tex, uv+o).a, z2 = texture(u_tex, uv-o).a;
        float dz = (0.5*(1.0/z1 + 1.0/z2) - wc) * c4.a*c4.a;          // metres the neighbourhood sits in front
        float range = step(abs(z1-c4.a), 1.3*u_aorad) * step(abs(z2-c4.a), 1.3*u_aorad);
        occ += clamp(dz/(u_aorad*0.5), 0.0, 1.0) * range;
    }
    float ssao = 1.0 - u_aostr*occ/14.0;
    float coc = coc_of(c4.a);
    vec3 c = c4.rgb; float wsum = 1.0;
    float R = max(coc, (u_aperture > 0.0) ? u_maxcoc*0.6 : coc);
    if(R > 0.35){
        float rot = 6.2831*hash13(vec3(gl_FragCoord.xy, 3.0));
        for(int i=1;i<=28;i++){
            float r = sqrt(float(i)/28.0)*R; float a = float(i)*2.39996 + rot;
            vec4 s = texture(u_tex, uv + vec2(cos(a),sin(a))*r/u_size);
            float sc = coc_of(s.a);
            // a tap contributes if its own blur disc reaches this pixel, and it is not a sharp object behind our blur
            float w = smoothstep(r-0.7, r+0.7, (s.a > c4.a) ? min(sc, coc) : sc);
            c += s.rgb*w; wsum += w;
        }
        c /= wsum;
    }
    c *= u_exposure * u_wb * ssao;
    vec2 q = uv-0.5; c *= 1.0 - u_vignette*dot(q,q)*2.0;
    c = c*(2.51*c+0.03)/(c*(2.43*c+0.59)+0.14);          // ACES filmic fit
    float l = dot(c, vec3(0.3,0.59,0.11)); c = mix(vec3(l), c, u_sat);
    c = pow(clamp(c,0.0,1.0), vec3(u_gamma/2.2));
    // sensor noise: luminance grain plus weaker per-channel (chroma) grain, stronger in the shadows of the signal
    float n = hash13(vec3(gl_FragCoord.xy, u_seed)) + hash13(vec3(gl_FragCoord.yx+17.0, u_seed*1.3)) - 1.0;
    vec3 nc = vec3(hash13(vec3(gl_FragCoord.xy, u_seed+3.1)), hash13(vec3(gl_FragCoord.xy, u_seed+5.7)), hash13(vec3(gl_FragCoord.xy, u_seed+9.3))) - 0.5;
    c += (n + 0.7*nc)*u_noise*(0.35+0.65*sqrt(max(l,0.0)));
    f_color = vec4(c, 1.0);
}
"""


def look_at_cv(eye, target, roll=0.0):
    """World->camera rotation/translation, OpenCV convention (x right, y down, z forward), world z up."""
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    up = np.array([0, 0, 1.0])
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-6:
        r = np.array([1.0, 0, 0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    c, s = np.cos(roll), np.sin(roll)
    r, d = c * r + s * d, -s * r + c * d
    R = np.stack([r, d, f])
    return R, -R @ np.asarray(eye, float)


def proj_from_K(K, W, H, near=0.01, far=20.0):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    P = np.zeros((4, 4))
    P[0, 0], P[0, 2] = 2 * fx / W, 2 * cx / W - 1
    P[1, 1], P[1, 2] = -2 * fy / H, -(2 * cy / H - 1)
    P[2, 2], P[2, 3] = (far + near) / (far - near), -2 * far * near / (far - near)
    P[3, 2] = 1
    return P


def mat4(R=None, t=None, s=1.0):
    M = np.eye(4)
    if R is not None:
        M[:3, :3] = np.asarray(R) * s
    else:
        M[:3, :3] *= s
    if t is not None:
        M[:3, 3] = t
    return M


def _b(M):
    return np.ascontiguousarray(np.asarray(M, np.float32).T).tobytes()


def ortho(l, r, b, t, n, f):
    M = np.eye(4)
    M[0, 0], M[1, 1], M[2, 2] = 2 / (r - l), 2 / (t - b), 2 / (f - n)
    M[0, 3], M[1, 3], M[2, 3] = -(r + l) / (r - l), -(t + b) / (t - b), -(f + n) / (f - n)
    return M


class Mesh:
    def __init__(self, ctx, progs, pos, normal, uv=None, color=None):
        n = len(pos)
        uv = np.zeros((n, 2), np.float32) if uv is None else uv
        color = np.ones((n, 3), np.float32) if color is None else color
        data = np.concatenate([pos, normal, uv, color], 1).astype(np.float32)
        self.vbo = ctx.buffer(data.tobytes())
        self.vao = ctx.vertex_array(progs["mesh"], [(self.vbo, "3f 3f 2f 3f", "in_pos", "in_normal", "in_uv", "in_color")])
        self.vao_depth = ctx.vertex_array(progs["depth"], [(self.vbo, "3f 32x", "in_pos")])
        self.n = n

    def release(self):
        self.vao.release(); self.vao_depth.release(); self.vbo.release()


def load_soup(path):
    z = np.load(path)
    pos, nrm = z["pos"].reshape(-1, 3), z["normal"].reshape(-1, 3)
    uv = z["uv"].reshape(-1, 2) if "uv" in z else None
    col = z["color"].reshape(-1, 3) if "color" in z else None
    return pos, nrm, uv, col


class Renderer:
    def __init__(self, max_w=640, max_h=640, msaa=4, textures: list[np.ndarray] | None = None, max_env=24, max_pbr=20):
        self.ctx = ctx = moderngl.create_context(standalone=True, backend="egl", require=330)
        self.progs = dict(
            mesh=ctx.program(vertex_shader=MESH_VS, fragment_shader=MESH_FS),
            depth=ctx.program(vertex_shader=DEPTH_VS, fragment_shader=DEPTH_FS),
            bg=ctx.program(vertex_shader=QUAD_VS, fragment_shader=BG_FS),
            acc=ctx.program(vertex_shader=QUAD_VS, fragment_shader=ACC_FS),
            post=ctx.program(vertex_shader=QUAD_VS, fragment_shader=POST_FS),
        )
        qb = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32).tobytes())
        self.quads = {k: ctx.vertex_array(self.progs[k], [(qb, "2f", "in_pos")]) for k in ("bg", "acc", "post")}
        self.msaa = msaa
        self.size = None
        self._fbo_cache = {}
        self._alloc(max_w, max_h)
        self.shadow_tex = ctx.depth_texture((2048, 2048))
        self.shadow_tex.compare_func = ""
        self.shadow_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.shadow_fbo = ctx.framebuffer(depth_attachment=self.shadow_tex)
        # static assets ------------------------------------------------------
        self.dice_meshes, self.atlases, self.prop_soups = {}, {}, {}
        for p in sorted((ASSETS / "dice").glob("*.npz")):
            self.dice_meshes[p.stem] = Mesh(ctx, self.progs, *load_soup(p))
        for p in sorted((ASSETS / "atlas").glob("*.png")):
            im = np.array(Image.open(p).convert("RGB"))[::-1].copy()
            t = ctx.texture(im.shape[1::-1], 3, im.tobytes())
            t.build_mipmaps(); t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR); t.anisotropy = 8.0
            self.atlases[p.stem] = t
        for p in sorted((ASSETS / "props").glob("*.npz")):
            self.prop_soups[p.stem] = load_soup(p)
        self.textures = []
        for im in textures or []:
            t = ctx.texture(im.shape[1::-1], 3, np.ascontiguousarray(im[::-1]).tobytes())
            t.build_mipmaps(); t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR); t.anisotropy = 8.0
            t.repeat_x = t.repeat_y = True
            self.textures.append(t)
        from dicetracker import envmaps
        self._envmaps = envmaps
        self.hdris, self.pbrs = envmaps.list_hdris(), envmaps.list_pbr()
        self._env_cache, self._pbr_cache, self.max_env, self.max_pbr = {}, {}, max_env, max_pbr
        white = ctx.texture((1, 1), 3, bytes([255, 255, 255]))
        self.white = white
        s = 1.0
        self.unit_quad = Mesh(ctx, self.progs,
                              np.array([[-s, -s, 0], [s, -s, 0], [s, s, 0], [-s, -s, 0], [s, s, 0], [-s, s, 0]], np.float32),
                              np.tile(np.array([[0, 0, 1]], np.float32), (6, 1)),
                              np.array([[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]], np.float32))
        self.static_mesh = None

    def _env(self, i):
        """LRU cache of GPU environment maps (texture + SH + key light)."""
        if i not in self._env_cache:
            if len(self._env_cache) >= self.max_env:
                old = next(iter(self._env_cache)); self._env_cache.pop(old)["gl"].release()
            e = self._envmaps.prepare(self.hdris[i])
            t = self.ctx.texture((e["tex"].shape[1], e["tex"].shape[0]), 3, np.ascontiguousarray(e["tex"]).tobytes(), dtype="f2")
            t.build_mipmaps(); t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR); t.repeat_x = True; t.repeat_y = False
            e = dict(e); e["gl"] = t
            self._env_cache[i] = e
        return self._env_cache[i]

    def _pbr(self, i):
        if i not in self._pbr_cache:
            if len(self._pbr_cache) >= self.max_pbr:
                old = next(iter(self._pbr_cache))
                for t in self._pbr_cache.pop(old):
                    t.release()
            ts = []
            for n in ("diff", "nor", "rough"):
                im = np.array(Image.open(self.pbrs[i] / f"{n}.jpg").convert("RGB"))[::-1].copy()
                t = self.ctx.texture(im.shape[1::-1], 3, im.tobytes())
                t.build_mipmaps(); t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR); t.anisotropy = 8.0
                ts.append(t)
            self._pbr_cache[i] = ts
        return self._pbr_cache[i]

    def _alloc(self, w, h):
        ctx = self.ctx
        self.size = (w, h)
        names = ("ms_fbo", "resolve_tex", "resolve_fbo", "acc_tex", "acc_fbo", "out_fbo", "id_fbo")
        if (w, h) in self._fbo_cache:          # one set of render targets per resolution, reused across clips
            for n, v in zip(names, self._fbo_cache[(w, h)]):
                setattr(self, n, v)
            return
        self.ms_fbo = ctx.framebuffer([ctx.renderbuffer((w, h), 4, samples=self.msaa, dtype="f2")], ctx.depth_renderbuffer((w, h), samples=self.msaa))
        self.resolve_tex = ctx.texture((w, h), 4, dtype="f2")
        self.resolve_fbo = ctx.framebuffer([self.resolve_tex])
        self.acc_tex = ctx.texture((w, h), 4, dtype="f2")
        self.acc_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.acc_fbo = ctx.framebuffer([self.acc_tex])
        self.out_fbo = ctx.framebuffer([ctx.renderbuffer((w, h), 3)])
        self.id_fbo = ctx.framebuffer([ctx.renderbuffer((w, h), 1)], ctx.depth_renderbuffer((w, h)))
        self._fbo_cache[(w, h)] = tuple(getattr(self, n) for n in names)

    # ------------------------------------------------------------------ scene setup
    def set_scene(self, scene: dict):
        """Upload per-clip static state (static geometry batch, uniforms that never change)."""
        if scene["W"] != self.size[0] or scene["H"] != self.size[1]:
            self._alloc(scene["W"], scene["H"])
        self.scene = scene
        if self.static_mesh is not None:
            self.static_mesh.release(); self.static_mesh = None
        P, N, C = [], [], []
        for pr in scene["props"]:
            pos, nrm, _, col = self.prop_soups[pr["name"]]
            c, s = np.cos(pr["yaw"]), np.sin(pr["yaw"])
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)
            P.append(pos * pr["scale"] @ R.T + np.array(pr["pos"], np.float32)); N.append(nrm @ R.T)
            cc = col if col is not None else np.ones_like(pos)
            C.append(np.clip(cc * np.array(pr["tint"], np.float32), 0, 1))
        if P:
            self.static_mesh = Mesh(self.ctx, self.progs, np.concatenate(P), np.concatenate(N), None, np.concatenate(C))
        m = self.progs["mesh"]
        L = scene["light"]
        env = self._env(L["env"])
        self.env_tex = env["gl"]
        bg = self.progs["bg"]
        for p in (m, bg):
            p["u_envyaw"].value = L["yaw"]; p["u_envscale"].value = L["envscale"]; p["u_env"].value = 7
        m["u_sh"].write(np.asarray(env["sh"], np.float32).tobytes())
        bg["u_bglod"].value = L["bglod"]
        m["u_keycol"].value = tuple(L["keycol"])
        m["u_keypoint"].value = int(L["keypoint"]); m["u_keyvec"].value = tuple(L["keyvec"])
        m["u_shadow_soft"].value = L["shadow_soft"]; m["u_shadow_strength"].value = L["shadow_strength"]; m["u_lightsize"].value = L.get("lightsize", 1.0)
        m["u_fillpos"].write(np.asarray(L["fillpos"], np.float32).tobytes()); m["u_fillcol"].write(np.asarray(L["fillcol"], np.float32).tobytes())
        m["u_palb"].value = 4; m["u_pnor"].value = 5; m["u_prough"].value = 6
        # light view-projection
        tgt = np.array(scene["focus"], float)
        if L["keypoint"]:
            eye = np.array(L["keyvec"], float)
            Rl, tl = look_at_cv(eye, tgt)
            d = np.linalg.norm(eye - tgt)
            ang = np.arctan(scene["shadow_radius"] / d)
            f = 1 / np.tan(ang)
            Pm = np.zeros((4, 4)); n_, f_ = max(0.02, d - 1.0), d + 1.5
            Pm[0, 0] = Pm[1, 1] = f; Pm[2, 2] = (f_ + n_) / (f_ - n_); Pm[2, 3] = -2 * f_ * n_ / (f_ - n_); Pm[3, 2] = 1
        else:
            eye = tgt + np.array(L["keyvec"], float) * 2.0
            Rl, tl = look_at_cv(eye, tgt)
            r = scene["shadow_radius"]
            Pm = ortho(-r, r, -r, r, 0.5, 4.0)
            Pm = Pm @ np.diag([1, 1, 1, 1.0])
            # ortho expects z forward positive already (cv convention) -> map z in [n,f] to [-1,1]
        self.light_vp = Pm @ mat4(Rl, tl)
        m["u_lightvp"].write(_b(self.light_vp))
        m["u_shadowmap"].value = 0; m["u_atlas"].value = 1; m["u_tex"].value = 2

    # ------------------------------------------------------------------ drawing
    def _draw_all(self, depth_only, vp, dice_poses, id_pass=False):
        sc = self.scene
        prog = self.progs["depth"] if depth_only else self.progs["mesh"]
        prog["u_viewproj"].write(_b(vp))
        m = prog
        I = _b(np.eye(4))

        def draw(mesh, model_bytes):
            m["u_model"].write(model_bytes)
            (mesh.vao_depth if depth_only else mesh.vao).render()

        if not depth_only:
            dp = np.zeros((MAX_DICE, 4), np.float32)
            for i, (d, (R, t)) in enumerate(zip(sc["dice"], dice_poses)):
                dp[i, :3] = t; dp[i, 3] = d["radius"]
            m["u_ndice"].value = len(dice_poses); m["u_dicepos"].write(dp.tobytes())
            dc = np.zeros((MAX_DICE, 3), np.float32)
            for i, d in enumerate(sc["dice"]):
                dc[i] = d["mat"]["bodyA"]
            m["u_dicecol"].write(dc.tobytes())
            m["u_metal"].value = 0.0; m["u_spec"].value = 1.0
        if id_pass:
            m["u_id"].value = 255.0
        # table + floor
        if not depth_only or id_pass:
            T = sc["table"]
            if not depth_only:
                m["u_mode"].value = 2; m["u_tmode"].value = T["mode"]; m["u_tcolA"].value = tuple(T["colA"]); m["u_tcolB"].value = tuple(T["colB"])
                m["u_tscale"].value = T["scale"]; m["u_tangle"].value = T["angle"]; m["u_rough"].value = T["rough"]; m["u_seed"].value = T["seed"]
                m["u_texscale"].value = T["texscale"]; m["u_spec"].value = T["spec"]
                (self.textures[T["tex"]] if self.textures else self.white).use(2)
                if T["mode"] == 6:
                    for unit, t in zip((4, 5, 6), self._pbr(T["pbr"])):
                        t.use(unit)
            draw(self.unit_quad, _b(mat4(np.diag([T["half"][0], T["half"][1], 1.0]), [T["center"][0], T["center"][1], 0])))
        # papers / mats (textured quads lying on the table)
        if not depth_only:
            m["u_mode"].value = 3; m["u_spec"].value = 0.6
            for q in sc["papers"]:
                self.textures[q["tex"]].use(2)
                m["u_tint"].value = tuple(q["tint"]); m["u_rough"].value = q["rough"]
                c, s = np.cos(q["yaw"]), np.sin(q["yaw"])
                R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([q["half"][0], q["half"][1], 1])
                draw(self.unit_quad, _b(mat4(R, [q["pos"][0], q["pos"][1], q["z"]])))
        # static props
        if self.static_mesh is not None:
            if not depth_only:
                m["u_mode"].value = 0; m["u_tint"].value = (1, 1, 1); m["u_rough"].value = sc["prop_rough"]; m["u_spec"].value = 1.0
                m["u_tscale"].value = sc.get("prop_texscale", 6.0); m["u_inkgloss"].value = sc.get("prop_detail", 0.5)
                for unit, t in zip((4, 5, 6), self._pbr(sc.get("prop_pbr", 0))):
                    t.use(unit)
            draw(self.static_mesh, I)
        # dice
        for i, (d, (R, t)) in enumerate(zip(sc["dice"], dice_poses)):
            if id_pass:
                m["u_id"].value = float(i + 1)
            if not depth_only:
                mt = d["mat"]
                m["u_mode"].value = 1
                self.atlases[d["atlas"]].use(1)
                m["u_bodyA"].value = tuple(mt["bodyA"]); m["u_bodyB"].value = tuple(mt["bodyB"]); m["u_ink"].value = tuple(mt["ink"])
                m["u_pattern"].value = mt["pattern"]; m["u_pfreq"].value = mt["pfreq"] / d["radius"]; m["u_transl"].value = mt["transl"]
                m["u_seed"].value = mt["seed"]; m["u_rough"].value = mt["rough"]; m["u_metal"].value = mt["metal"]; m["u_inkgloss"].value = mt["inkgloss"]
                m["u_spec"].value = mt["spec"]; m["u_pipdepth"].value = mt.get("pipdepth", 0.0006) * d["scale"]
            draw(self.dice_meshes[d["mesh"]], _b(mat4(R, t, d["scale"])))

    def render_ids(self, cam_R, cam_t, K, poses):
        """Object-ID image only (0 nothing, i+1 die i, 255 other geometry) -- used for line-of-sight checks."""
        ctx, sc = self.ctx, self.scene
        W, H = sc["W"], sc["H"]
        vp = proj_from_K(K, W, H) @ mat4(cam_R, cam_t)
        self.id_fbo.use(); ctx.viewport = (0, 0, W, H); ctx.enable(moderngl.DEPTH_TEST); ctx.disable(moderngl.BLEND)
        self.id_fbo.clear(0, 0, 0, 1, depth=1.0)
        self._draw_all(True, vp, poses, id_pass=True)
        return np.frombuffer(self.id_fbo.read(components=1, alignment=1), np.uint8).reshape(H, W)[::-1]

    def render(self, cam_R, cam_t, K, dice_pose_samples, post, want_ids=True):
        """Render one frame.

        dice_pose_samples: list (sub-frames across the shutter) of lists of (R, t) per die.
        Returns (rgb uint8 HxWx3, id uint8 HxW or None).  ids: 0 nothing, i+1 die i, 255 other geometry.
        """
        ctx, sc = self.ctx, self.scene
        W, H = sc["W"], sc["H"]
        V = mat4(cam_R, cam_t)
        vp = proj_from_K(K, W, H) @ V
        campos = -cam_R.T @ cam_t
        m = self.progs["mesh"]
        m["u_campos"].value = tuple(campos)
        bg = self.progs["bg"]
        bg["u_invrot"].write(np.ascontiguousarray(cam_R.astype(np.float32)).tobytes())  # row-major R == column-major R^T
        bg["u_k"].value = (K[0, 0], K[1, 1], K[0, 2], K[1, 2]); bg["u_size"].value = (W, H)
        S = len(dice_pose_samples)
        self.acc_fbo.use(); ctx.viewport = (0, 0, W, H); ctx.clear(0, 0, 0, 0)
        for poses in dice_pose_samples:
            # shadow pass
            self.shadow_fbo.use(); ctx.viewport = (0, 0, 2048, 2048); ctx.enable(moderngl.DEPTH_TEST); ctx.disable(moderngl.BLEND)
            self.shadow_fbo.clear(depth=1.0)
            self._draw_all(True, self.light_vp, poses)
            # colour pass
            self.ms_fbo.use(); ctx.viewport = (0, 0, W, H)
            self.ms_fbo.clear(0, 0, 0, 6.0, depth=1.0)
            self.env_tex.use(7)
            ctx.disable(moderngl.DEPTH_TEST)
            self.quads["bg"].render(moderngl.TRIANGLE_STRIP)
            ctx.enable(moderngl.DEPTH_TEST)
            self.shadow_tex.use(0)
            self._draw_all(False, vp, poses)
            ctx.copy_framebuffer(self.resolve_fbo, self.ms_fbo)
            self.acc_fbo.use(); ctx.disable(moderngl.DEPTH_TEST); ctx.enable(moderngl.BLEND); ctx.blend_func = (moderngl.ONE, moderngl.ONE)
            self.resolve_tex.use(3); self.progs["acc"]["u_tex"].value = 3; self.progs["acc"]["u_w"].value = 1.0 / S
            self.quads["acc"].render(moderngl.TRIANGLE_STRIP)
            ctx.disable(moderngl.BLEND)
        # post
        self.out_fbo.use(); ctx.viewport = (0, 0, W, H)
        p = self.progs["post"]
        self.acc_tex.use(3); p["u_tex"].value = 3; p["u_size"].value = (W, H)
        for k, v in post.items():
            p["u_" + k].value = tuple(v) if isinstance(v, (list, tuple, np.ndarray)) else v
        self.quads["post"].render(moderngl.TRIANGLE_STRIP)
        rgb = np.frombuffer(self.out_fbo.read(components=3, alignment=1), np.uint8).reshape(H, W, 3)
        ids = None
        if want_ids:
            self.id_fbo.use(); ctx.enable(moderngl.DEPTH_TEST)
            self.id_fbo.clear(0, 0, 0, 1, depth=1.0)
            self._draw_all(True, vp, dice_pose_samples[S // 2], id_pass=True)
            ids = np.frombuffer(self.id_fbo.read(components=1, alignment=1), np.uint8).reshape(H, W)[::-1]
        return rgb, ids
