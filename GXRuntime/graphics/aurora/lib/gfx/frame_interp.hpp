#pragma once

// In-between frames for a 30 FPS game on a 60 Hz display.
//
// The game keeps its own 30 steps a second; only the renderer changes. Every
// gxcore draw carries its complete transform state (VertexShaderConstants:
// position, normal, projection and texture matrices, lights), and its vertices
// stay in object space. So an in-between frame is the finished frame drawn a
// second time with each draw's constants blended halfway toward the same draw
// in the previous frame, and nothing else recorded again.
//
// Recording (the GX translation thread): each draw is keyed by its raw vertex
// stream (the indices or direct attributes of the FIFO payload, which a model
// sends identically every frame) and its occurrence of that key in the frame.
// blend_draw() matches it to the previous frame, rejects a pair that is not
// plausibly the same object a frame apart, and returns the blended constants,
// which the draw pushes as a second uniform block. A frame where too many
// matches are rejected is a camera cut and is not interpolated. Copies of one
// model (grass, bushes, trees) share a key and are culled one by one, so
// their order shifts: they are matched by where the camera's motion, which
// the draws with a unique key vote for, carries each copy of the frame before.
//
// Presenting (the render worker): the finished frame is copied aside, its
// passes are encoded once more with the blended blocks and presented at once,
// and the real frame follows half a game frame later.

#include <array>
#include <cstdint>
#include <vector>

#include <gxruntime/gxcore/shader.hpp>

namespace aurora::gfx::frame_interp {

bool enabled() noexcept;
void set_enabled(bool enabled) noexcept;

// How copies paired by their centre find their copy in the frame before
// (DOL_AURORA_FRAME_INTERP_CENTRE_GRID): through a grid of where they are (On,
// the default), by scanning every copy (Off, "0"), or both, the scan's pick
// used and the draws the grid picks otherwise counted (Verify, "verify").
enum class CentreGrid { Off, On, Verify };
void set_centre_grid(CentreGrid mode) noexcept;
// In Verify: the draws both paired, and those the grid paired otherwise.
uint64_t centre_grid_checks() noexcept;
uint64_t centre_grid_mismatches() noexcept;

// What a game frame's real frame made that its in-between frames may take as
// it is instead of making their own (the sun shadow map, common.cpp render()).
// The real frame is encoded first, then its in-between frames. begin() at each
// pass of a frame: true at the frame's first pass, and `taken` says whether
// this frame takes the real frame's. An in-between frame takes it when
// `allowed` (the switch), `held` (what the real frame made is usable) and the
// real frame last begun was its own game frame's; one that makes its own
// replaces what is held, so the frames after it don't take that for the real
// frame's.
struct RealFrameShare {
  uint64_t frameKey = UINT64_MAX;  // the frame (real or in-between) last begun
  uint64_t gameFrame = UINT64_MAX; // the game frame whose real frame made what is held
  bool taken = false;              // the frame last begun takes the real frame's
  bool begin(uint64_t key, uint64_t game, bool between, bool allowed, bool held) noexcept {
    if (key == frameKey)
      return false;
    frameKey = key;
    taken = between && allowed && held && game == gameFrame;
    if (!taken)
      gameFrame = between ? UINT64_MAX : game;
    return true;
  }
};

// In-between frames per game frame: 1 (60 Hz from 30) or 3 (120 Hz), at
// t = step / (steps + 1). A change takes effect at the next game frame;
// frame_steps() is the recording frame's.
// In-between frames a game frame, at most: 7 shows 240 a second (a 240 Hz
// display), 3 shows 120 and 1 shows 60.
constexpr int kMaxSteps = 7;
void set_steps(int steps) noexcept;
int steps() noexcept;
int frame_steps() noexcept;
// Rendering fell behind (the GPU a game frame behind, the game waiting on the
// render worker, a long wait for a drawable): the next game frames get fewer
// in-between frames, or none (frame_skipped), until it has been calm a while.
// `waitMs` is how long the wait that found it took.
enum class OverloadCause : uint8_t {
  RenderWorker, // the game waited for a frame slot (the render worker behind)
  GpuStaging,   // the game waited for a staging buffer (the GPU behind)
  GpuBehind,    // no in-between staging free: the GPU a game frame behind
  LateDrawable, // the swapchain held back a drawable
  Count,
};
void note_overload(OverloadCause cause, double waitMs) noexcept;
const char* overload_reason(OverloadCause cause) noexcept;
bool frame_skipped() noexcept;
// DOL_AURORA_FRAME_INTERP_PACING=step (the menu's "Step down", experimental): 120 Hz and up drop one in-between
// frame at a time, and common.cpp's overload checks leave out a catch-up frame and waits while pipelines compile.
bool stepped_pacing() noexcept;

// Counts since the start, for attributing missing in-between frames
// (DOL_AURORA_FRAME_INTERP_STATS=1 logs them each second as [interp-stats]).
// Each presenting frame's verdict lands in exactly one of delivered, skipped
// (pacing gave it none), cut (a state load or a scene cut), rejected (its
// draws did not match the frame before) or idle (nothing to blend, or off),
// or, never reaching the verdict, unstaged (note_unstaged).
struct Stats {
  uint64_t overloads[static_cast<size_t>(OverloadCause::Count)];
  double waitMs[static_cast<size_t>(OverloadCause::Count)];
  uint64_t delivered, skipped, cut, rejected, idle;
  uint64_t unstaged; // presenting frames with no in-between staging (or it overflowed)
  uint64_t drops, raises; // pacing budget changes
  // Per-draw work: jobs queued to the helper, jobs that copied the whole
  // constants block, blocks pooled for the next frame's matching, and draws
  // that produced a blended block.
  uint64_t jobs, copied, pooled, blended;
};
Stats stats() noexcept;
void note_unstaged() noexcept;
// Recording thread: a job queued for the helper, and whether it carried its own
// copy of the constants block.
void note_job(bool copiedConstants) noexcept;
// A save state was loaded: the next game frame gets no in-between frames, as
// the frame before it is not the one it follows.
void request_cut() noexcept;

// The key for a draw's vertex stream; 0 when the plan carries no payload.
uint64_t draw_key(const gxruntime::gxcore::DrawPlan& plan) noexcept;

// For a draw with per-vertex matrix indices (a skinned model): bit r set when
// a vertex uses the position matrix starting at XF row r. 0 otherwise.
uint64_t used_matrix_rows(const gxruntime::gxcore::DrawPlan& plan) noexcept;

// What blend_draw() needs of a draw besides its constants, captured from its
// plan on the recording thread (the draw may be matched later, on another
// thread): its key and indexed matrix rows, three of its vertices (for a
// model the game skins on the CPU; see vertex_motion()), and stable indexed
// meshes' or tagged particles' positions (x, y, z per decoded vertex).
struct DrawInput {
  uint64_t key = 0;
  uint64_t usedMatrixRows = 0;
  bool haveSamples = false;
  std::array<float, 9> samples{};
  std::vector<float> positions;
  // Direct UVs of indexed meshes, packed per vertex in mask-bit order.
  std::vector<float> texcoords;
  uint8_t texcoordMask = 0;
  bool tagged = false;
  uint32_t age = 0;
  // A depth-disabled direct-position 2D sprite: match its transformed bounds
  // rather than its occurrence among copies of one texture.
  bool screenSpace = false;
  std::array<float, 2> screenCenter{};
  std::array<float, 2> screenExtent{};
  // An untagged direct-position draw in the scene (a cloud, a wave crest):
  // the centre of its vertices, which tells apart copies that share one
  // matrix (the view's).
  bool haveCentre = false;
  std::array<float, 3> centre{};
  // The mean distance of its vertices from it. With its positions kept, its
  // vertices are blended with its counterpart's (a ripple's growing rings).
  float radius = 0.f;
  // A strip through an emitter's particles (trail_strip() in frame_interp.cpp).
  bool trail = false;
  // A night star (camera_anchored() in frame_interp.cpp): its centre is kept
  // from the camera's eye, and its in-between frames go with the camera.
  bool cameraAnchored = false;
  // Bit per texgen that maps the vertex's position through its own texture
  // matrix (position_texgens() in frame_interp.cpp): one that projects onto
  // the screen follows the in-between position matrix (the heat haze).
  uint8_t positionTexgens = 0;
};
// `positionsWritten`: whether the game wrote an indexed draw's position array
// this frame or the one before (gxcore_draw's positions_written()). Only such
// meshes (the sea, cloth, a flag) are blended vertex by vertex; the rest move
// with their matrices, batched, without the copies that costs.
void capture_draw(const gxruntime::gxcore::DrawPlan& plan, DrawInput& out, bool positionsWritten = true) noexcept;
// A draw of the kind that is blended vertex by vertex when its vertices move
// (its key follows its topology, so it is the same whether or not they do).
bool may_blend_vertices(const gxruntime::gxcore::DrawPlan& plan) noexcept;
// These draws need independent vertex ranges in each in-between frame.
bool blends_vertices(const gxruntime::gxcore::DrawPlan& plan, bool positionsWritten = true) noexcept;

// Once per submitted gxcore draw, in draw order, on one thread at a time.
// Returns the constants the draw uses in the in-between frame, or nullptr
// when they are its own (no match, an implausible match, or nothing moved).
// The pointer is valid until the next call. repeats_last_draw: `current` is
// the constants of the draw before this one (the caller already compared
// them), so they are not compared again, and an in-between block made from
// the same match is reused. pixel: a TEV draw's pixel constants, whose
// colours are blended with its counterpart's (blended_pixel()).
const gxruntime::gxcore::VertexShaderConstants* blend_draw(const DrawInput& input,
                                                           const gxruntime::gxcore::VertexShaderConstants& current,
                                                           bool repeats_last_draw = false,
                                                           const gxruntime::gxcore::PixelShaderConstants* pixel = nullptr);
// A draw known by its key and rows alone (no samples or positions).
const gxruntime::gxcore::VertexShaderConstants* blend_draw(
    uint64_t key, uint64_t used_matrix_rows,
    const gxruntime::gxcore::VertexShaderConstants& current, bool repeats_last_draw = false);
// After a blend_draw() that returned a block: each step's (the returned
// pointer is step 0's), valid until the next call.
const gxruntime::gxcore::VertexShaderConstants* blended_step(int step) noexcept;

// For a draw whose positions came in its payload (particles, the sword's
// trail): after blend_draw(), a step's in-between positions (x, y, z per
// decoded vertex), valid until the next call, or nullptr when it draws its own.
const float* blended_positions(int step = 0) noexcept;
// A matched indexed mesh's direct UVs, packed in mask-bit order, or nullptr.
// Their mask and data remain valid until the next blend_draw().
const float* blended_texcoords(int step = 0) noexcept;
uint8_t blended_texcoord_mask() noexcept;

// After a blend_draw() given pixel constants: a step's, with the TEV colour
// and konst registers and the fog colour blended toward the counterpart's
// (a fade, a particle's colour over its life, a flash), valid until the next
// call, or nullptr when they are its own (no counterpart, or the same).
const gxruntime::gxcore::PixelShaderConstants* blended_pixel(int step) noexcept;

// Whether the last blend_draw() returned the same in-between block as the call
// before it (its bytes unchanged), so the caller need not compare them.
bool last_blend_repeated() noexcept;

// Why the last blend_draw() returned what it did, for the per-draw trace
// (DOL_AURORA_FRAME_INTERP_TRACE=game frame number).
const char* last_outcome() noexcept;
bool tracing() noexcept;

// Recording thread, when a presenting frame ends: whether it gets an
// in-between frame.
bool frame_verdict() noexcept;

// An in-between frame's camera, for what is drawn from the camera after the
// frame (post_fx's shadows and lights): its inverse view is the real frame's
// times `relative`, which puts it where the step's matrices put the scenery
// (blend_relative()); and the step's blend weight from the frame before.
struct CameraStep {
  float relative[3][4];
  float t;
};
// Recording thread, after frame_verdict(): each in-between step's camera
// (frame_steps() of them). Without the frame's camera motion (its scenery was
// blended from each draw's own matrices) `relative` stays the real frame's,
// and this returns false.
bool camera_steps(CameraStep out[kMaxSteps]) noexcept;

// At every present (a game frame boundary), with recording stopped.
void end_game_frame() noexcept;

// Render worker: set while the in-between frame's passes are encoded.
bool encoding_interpolated() noexcept;
void set_encoding_interpolated(bool value) noexcept;

// Debug dumps (DOL_AURORA_FRAME_INTERP_DUMP=dir, _FROM/_TO = game frame
// numbers): the render worker writes the real and in-between images there.
const char* dump_directory() noexcept;
bool dump_frame(uint64_t frame) noexcept;
uint64_t game_frame_number() noexcept;

} // namespace aurora::gfx::frame_interp
