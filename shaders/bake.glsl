// Ocean baker on the graphics card (GLSL ES 3.00). One pass, no history, breaking crests included.
//
// Draw a grid of (n + 2 margin + 1)^2 points as triangles into a target of m by m pixels, 32 bit float RGBA, with the depth test on LESS
// and the depth cleared to 1. The sea is seen from straight above, so the depth test keeps the highest layer. margin: cells of the repeating
// sea drawn past each edge, more than the largest push divided by the cell.
//
// Out: height, where the water came from less where it is (x, z), and squeeze (area after the push over area before).
// The page in page/index.html runs this same text, and tools/check_shader.py compares it with the Python version.

//// vertex
#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
uniform sampler2D sea;        // push x, height, push z in metres, n by n, repeating
uniform int n, margin;        // samples a side, cells drawn past the edge
uniform float size;           // side of the tile in metres
uniform float tallest;        // no wave is higher than this
out vec2 rest;                // resting place, in samples
void main() {
  int w = n + 2 * margin + 1; ivec2 q = ivec2(gl_VertexID % w, gl_VertexID / w) - margin;
  vec3 d = texelFetch(sea, (q + n * 4) % n, 0).xyz; rest = vec2(q); vec2 p = (rest + 0.5) / float(n) + d.xz / size;
  gl_Position = vec4(p * 2.0 - 1.0, -d.y / tallest, 1.0);
}

//// fragment
#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
uniform sampler2D sea; uniform int n, m; uniform float size;
in vec2 rest; out vec4 result;
// The sea between samples (Catmull and Rom), with its slopes along x and z
void look(vec2 at, out vec3 d, out vec3 dx, out vec3 dz) {
  vec2 b = floor(at), f = at - b; ivec2 i = ivec2(b); d = dx = dz = vec3(0.0);
  vec4 wx = vec4(((-0.5 * f.x + 1.0) * f.x - 0.5) * f.x, (1.5 * f.x - 2.5) * f.x * f.x + 1.0, ((-1.5 * f.x + 2.0) * f.x + 0.5) * f.x, (0.5 * f.x - 0.5) * f.x * f.x);
  vec4 wz = vec4(((-0.5 * f.y + 1.0) * f.y - 0.5) * f.y, (1.5 * f.y - 2.5) * f.y * f.y + 1.0, ((-1.5 * f.y + 2.0) * f.y + 0.5) * f.y, (0.5 * f.y - 0.5) * f.y * f.y);
  vec4 sx = vec4((-1.5 * f.x + 2.0) * f.x - 0.5, (4.5 * f.x - 5.0) * f.x, (-4.5 * f.x + 4.0) * f.x + 0.5, (1.5 * f.x - 1.0) * f.x);
  vec4 sz = vec4((-1.5 * f.y + 2.0) * f.y - 0.5, (4.5 * f.y - 5.0) * f.y, (-4.5 * f.y + 4.0) * f.y + 0.5, (1.5 * f.y - 1.0) * f.y);
  for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) {
    vec3 v = texelFetch(sea, (i + ivec2(c - 1, r - 1) + n * 4) % n, 0).xyz; d += v * wx[c] * wz[r]; dx += v * sx[c] * wz[r]; dz += v * wx[c] * sz[r];
  }
}
void main() {
  float cell = size / float(n); vec2 here = gl_FragCoord.xy * float(n) / float(m) - 0.5, at = rest; vec3 d, dx, dz; bool good = false;
  for (int k = 0; k < 5; k++) {                       // Newton's method, starting from the triangle that was drawn
    look(at, d, dx, dz); vec2 miss = at + d.xz / cell - here; if (abs(miss.x) + abs(miss.y) < 1e-4) { good = true; break; }
    float a = 1.0 + dx.x / cell, b = dz.x / cell, c = dx.z / cell, e = 1.0 + dz.z / cell, det = a * e - b * c; if (abs(det) < 1e-3) break;
    vec2 go = vec2(e * miss.x - b * miss.y, a * miss.y - c * miss.x) / det; float r = length(go); at -= r > 0.75 ? go * 0.75 / r : go;
  }
  if (!good) { look(at, d, dx, dz); vec2 miss = at + d.xz / cell - here; good = abs(miss.x) + abs(miss.y) < 2e-3; }
  if (!good || distance(at, rest) > 2.5) { at = rest; look(at, d, dx, dz); }
  result = vec4(d.y, (at - here) * cell, (1.0 + dx.x / cell) * (1.0 + dz.z / cell) - dz.x * dx.z / (cell * cell));
}
