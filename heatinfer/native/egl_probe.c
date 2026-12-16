/* EGL/GLES2 探针: 无 SurfaceFlinger 的 pbuffer 离屏渲染, 验证 shell 域能否驱动 GPU.
 * 用法: egl_probe [seconds]  打印 fps; 配合 gpubusy 判断 GPU 是否真在干活. */
#include <EGL/egl.h>
#include <GLES2/gl2.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static const char *VS =
    "attribute vec2 p; void main(){ gl_Position = vec4(p,0.,1.); }";
static const char *FS =
    "precision mediump float; uniform float t;"
    "void main(){ vec2 u = gl_FragCoord.xy/512.0; float a = 0.0;"
    " for(int i=0;i<220;i++){ float fi = float(i);"
    "   a += sin(u.x*3.1+fi+t)*cos(u.y*2.7-fi*0.7+t); }"
    " gl_FragColor = vec4(a*0.01, a*0.02, a*0.03, 1.0); }";

static double now(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    double dur = argc > 1 ? atof(argv[1]) : 8.0;
    EGLDisplay d = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (d == EGL_NO_DISPLAY) { printf("EGL_NO_DISPLAY\n"); return 1; }
    EGLint maj, min;
    if (!eglInitialize(d, &maj, &min)) { printf("eglInitialize fail %x\n", eglGetError()); return 1; }
    printf("EGL %d.%d\n", maj, min);
    EGLint cfgattr[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT,
                        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_NONE};
    EGLConfig cfg; EGLint n;
    if (!eglChooseConfig(d, cfgattr, &cfg, 1, &n) || n < 1) { printf("chooseConfig fail\n"); return 1; }
    EGLint pbattr[] = {EGL_WIDTH, 1024, EGL_HEIGHT, 1024, EGL_NONE};
    EGLSurface s = eglCreatePbufferSurface(d, cfg, pbattr);
    if (s == EGL_NO_SURFACE) { printf("pbuffer fail %x\n", eglGetError()); return 1; }
    EGLint ctxattr[] = {EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE};
    EGLContext c = eglCreateContext(d, cfg, EGL_NO_CONTEXT, ctxattr);
    if (c == EGL_NO_CONTEXT) { printf("context fail %x\n", eglGetError()); return 1; }
    if (!eglMakeCurrent(d, s, s, c)) { printf("makeCurrent fail %x\n", eglGetError()); return 1; }
    printf("GL_RENDERER: %s\n", glGetString(GL_RENDERER));

    GLuint vs = glCreateShader(GL_VERTEX_SHADER), fs = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(vs, 1, &VS, NULL); glCompileShader(vs);
    glShaderSource(fs, 1, &FS, NULL); glCompileShader(fs);
    GLint ok; glGetShaderiv(fs, GL_COMPILE_STATUS, &ok);
    if (!ok) { char log[512]; glGetShaderInfoLog(fs, 512, NULL, log); printf("fs compile: %s\n", log); return 1; }
    GLuint pr = glCreateProgram();
    glAttachShader(pr, vs); glAttachShader(pr, fs); glLinkProgram(pr); glUseProgram(pr);
    GLint loc = glGetAttribLocation(pr, "p"), ut = glGetUniformLocation(pr, "t");
    const float quad[] = {-1,-1, 3,-1, -1,3};
    glVertexAttribPointer(loc, 2, GL_FLOAT, GL_FALSE, 0, quad);
    glEnableVertexAttribArray(loc);
    glViewport(0, 0, 1024, 1024);

    double t0 = now(); long frames = 0;
    while (now() - t0 < dur) {
        glUniform1f(ut, (float)(now() - t0));
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glFinish();
        frames++;
    }
    double el = now() - t0;
    printf("frames=%ld elapsed=%.2fs fps=%.1f\n", frames, el, frames / el);
    eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroySurface(d, s); eglDestroyContext(d, c); eglTerminate(d);
    return 0;
}