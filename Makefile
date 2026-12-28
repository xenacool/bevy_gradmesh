EXAMPLES = hello_sphere shapes architecture styles style_lerp ramps_and_relief mix_spaces curves animated_curves_3d pbr_effects arbitrary_shapes composed_shapes sdf_dash_gallery sdf_lerp sdf_csg sweep terrain road spline_relax_and_twist lod_and_culling character_creator immediate polyline deformation retained gradient_2d sdf_2d standalone instanced instanced_mesh_swap appearance lerp lerp_2d path_booleans path_stroke_offset sdf_2d_patterns instanced_2d instanced_2d_dynamic

# Examples that change over time are recorded as animated GIF; the rest are still PNGs.
STILLS = hello_sphere shapes architecture styles mix_spaces curves pbr_effects arbitrary_shapes composed_shapes sdf_dash_gallery sweep terrain road path_stroke_offset sdf_2d_patterns instanced_2d
# Animations are downscaled and palette-optimized to keep each file compact and sharp.
ANIMATION_WIDTH = 480
ANIMATION_FPS = 20
ANIMATIONS = style_lerp ramps_and_relief animated_curves_3d sdf_lerp sdf_csg spline_relax_and_twist lod_and_culling character_creator immediate polyline deformation retained gradient_2d sdf_2d standalone instanced instanced_mesh_swap appearance lerp lerp_2d path_booleans instanced_2d_dynamic

# Examples that require the pbr feature (required-features in Cargo.toml).
# The capture macros add --features pbr for these so screenshot capture doesn't fail.
# Each gets a flag variable so exact matching works (findstring is substring-only).
pbr_example_hello_sphere = 1
pbr_example_architecture = 1
pbr_example_ramps_and_relief = 1
pbr_example_lod_and_culling = 1
pbr_example_animated_curves_3d = 1
pbr_example_style_lerp = 1
pbr_example_spline_relax_and_twist = 1
pbr_example_character_creator = 1
pbr_example_immediate = 1
pbr_example_instanced = 1
pbr_example_instanced_mesh_swap = 1
pbr_example_pbr_effects = 1
pbr_example_shapes = 1
pbr_example_styles = 1
pbr_example_sweep = 1
pbr_example_terrain = 1
pbr_example_road = 1
pbr_example_composed_shapes = 1
pbr_example_appearance = 1
pbr_example_deformation = 1
pbr_example_retained = 1

.PHONY: $(EXAMPLES) all-examples book screenshots clean verify-wgsl verify-web

all-examples:
	cargo build --examples

book:
	mdbook build book

$(EXAMPLES):
	cargo run --example $@

# Detect whether we need a virtual display for screenshot capture
# XVFB_RUN is set to "xvfb-run --auto-servernum --server-args='-screen 0 1280x720x24'" when no display is found
XVFB_RUN := $(shell if [ -z "$$DISPLAY" ] && [ -z "$$WAYLAND_DISPLAY" ] && [ -z "$$WAYLAND_SOCKET" ] && command -v xvfb-run >/dev/null 2>&1; then echo "xvfb-run --auto-servernum --server-args='-screen 0 1280x720x24'"; fi)

# Helper: returns "--features pbr" if pbr_example_$(1) is set, else empty.
# Uses per-example flag variables for exact matching (findstring is substring-only).
define pbr_flag
$(if $(pbr_example_$(1)),--features pbr,)
endef

# Arguments: example name. Still screenshot saved to screenshots/screenshot_<name>.png.
define capture_screenshot
	@echo "=== Capturing $(1) screenshot ==="
	cargo build --example $(1) $(call pbr_flag,$(1))
	$(XVFB_RUN) env DSD_SCREENSHOT=1 timeout 120 "$${CARGO_TARGET_DIR:-target}/debug/examples/$(1)" 2>&1 || true
	@if [ -f screenshot_$(1).png ]; then \
		if command -v ffmpeg >/dev/null 2>&1; then \
			ffmpeg -y -v error -i screenshot_$(1).png -vf "scale='min(1280,iw)':-1:flags=lanczos" screenshots/screenshot_$(1).png && rm -f screenshot_$(1).png; \
		elif command -v pngcrush >/dev/null 2>&1; then \
			pngcrush -rem all -reduce screenshot_$(1).png screenshots/screenshot_$(1).png; \
			rm -f screenshot_$(1).png; \
		else \
			mv screenshot_$(1).png screenshots/; \
		fi \
	else \
		echo "Warning: no screenshot produced for $(1)"; \
	fi
endef

# Arguments: example name. Frames are captured on a fixed 30fps clock (one app tick is one
# frame), so they are encoded at 30fps and the animation plays back in real time. Frames are
# saved in the gitignored `frames/` directory and removed after encoding.
define capture_animation
	@echo "=== Capturing $(1) animation ==="
	@mkdir -p frames
	@rm -f frames/screenshot_$(1)_frame_*.ppm
	cargo build --example $(1) $(call pbr_flag,$(1))
	$(XVFB_RUN) env DSD_SCREENSHOT=1 timeout 600 "$${CARGO_TARGET_DIR:-target}/debug/examples/$(1)" 2>&1 || true
	@if ls frames/screenshot_$(1)_frame_*.ppm 1>/dev/null 2>&1; then \
		echo "Encoding frames to GIF..."; \
		ffmpeg -y -v error -framerate 30 -i frames/screenshot_$(1)_frame_%04d.ppm \
			-vf "fps=$(ANIMATION_FPS),scale=$(ANIMATION_WIDTH):-2:flags=lanczos,split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3" \
			-loop 0 \
			screenshots/screenshot_$(1).gif && \
		echo "Saved screenshots/screenshot_$(1).gif" || \
		echo "Warning: ffmpeg GIF encoding failed for $(1)"; \
		rm -f frames/screenshot_$(1)_frame_*.ppm; \
	else \
		echo "Warning: no frames found for $(1)"; \
	fi
endef

# One target per example: `make screenshot-<name>` refreshes just that file.
$(addprefix screenshot-,$(STILLS)): screenshot-%:
	@mkdir -p screenshots
	$(call capture_screenshot,$*)

$(addprefix screenshot-,$(ANIMATIONS)): screenshot-%:
	@mkdir -p screenshots
	$(call capture_animation,$*)

# Builds all examples once, executes the compiled binaries directly without 36 cargo
# invocations, and overlaps ffmpeg PNG/GIF encoding in background jobs while the next
# example renders.
screenshots:
	@set -eu; \
	echo "=== Building all examples ==="; \
	cargo build --examples; \
	mkdir -p screenshots frames; \
	bin_dir="$${CARGO_TARGET_DIR:-target}/debug/examples"; \
	pids=""; \
	for name in $(STILLS); do \
		echo "=== Capturing $$name screenshot ==="; \
		$(XVFB_RUN) env DSD_SCREENSHOT=1 timeout 120 "$$bin_dir/$$name" 2>&1 || true; \
		if [ -f "screenshot_$$name.png" ]; then \
			( \
				if command -v ffmpeg >/dev/null 2>&1; then \
					ffmpeg -y -v error -i "screenshot_$$name.png" -vf "scale='min(1280,iw)':-1:flags=lanczos" "screenshots/screenshot_$$name.png" && rm -f "screenshot_$$name.png"; \
				elif command -v pngcrush >/dev/null 2>&1; then \
					pngcrush -rem all -reduce "screenshot_$$name.png" "screenshots/screenshot_$$name.png" && rm -f "screenshot_$$name.png"; \
				else \
					mv "screenshot_$$name.png" screenshots/; \
				fi \
			) & \
			pids="$$pids $$!"; \
		else \
			echo "Warning: no screenshot produced for $$name"; \
		fi; \
	done; \
	for pid in $$pids; do wait "$$pid" || true; done; \
	prev_gif_pid=""; \
	for name in $(ANIMATIONS); do \
		echo "=== Capturing $$name animation ==="; \
		rm -f "frames/screenshot_$${name}_frame_"*.ppm; \
		$(XVFB_RUN) env DSD_SCREENSHOT=1 timeout 600 "$$bin_dir/$$name" 2>&1 || true; \
		if [ -n "$$prev_gif_pid" ]; then wait "$$prev_gif_pid" || true; prev_gif_pid=""; fi; \
		if ls "frames/screenshot_$${name}_frame_"*.ppm 1>/dev/null 2>&1; then \
			( \
				ffmpeg -y -v error -framerate 30 -i "frames/screenshot_$${name}_frame_%04d.ppm" \
					-vf "fps=$(ANIMATION_FPS),scale=$(ANIMATION_WIDTH):-2:flags=lanczos,split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3" \
					-loop 0 "screenshots/screenshot_$$name.gif" && \
				echo "Saved screenshots/screenshot_$$name.gif" || \
				echo "Warning: ffmpeg GIF encoding failed for $$name"; \
				rm -f "frames/screenshot_$${name}_frame_"*.ppm \
			) & \
			prev_gif_pid="$$!"; \
		else \
			echo "Warning: no frames found for $$name"; \
		fi; \
	done; \
	if [ -n "$$prev_gif_pid" ]; then wait "$$prev_gif_pid" || true; fi; \
	echo "=== Screenshots saved to screenshots/ ==="; \
	ls -la screenshots/

clean:
	cargo clean

# Validate all embedded .wesl shaders through Chromium Dawn/Tint WebGPU createShaderModule.
verify-wgsl:
	@set -eu; tmpdir=$$(mktemp -d "$${TMPDIR:-/tmp}/gradmesh-verify.XXXXXX"); \
	trap 'case "$$tmpdir" in */gradmesh-verify.*) rm -rf -- "$$tmpdir";; esac' EXIT; \
	GRADMESH_WGSL_DUMP_DIR="$$tmpdir" cargo test --test shader_portability dump_expanded_wgsl_for_dawn -- --ignored --nocapture && \
	node scripts/verify_web.mjs wgsl "$$tmpdir"

# Build the combined web_smoke example to wasm32 and verify both WebGPU and WebGL2 in headless Chrome.
verify-web:
	@set -eu; tmpdir=$$(mktemp -d "$${TMPDIR:-/tmp}/gradmesh-verify.XXXXXX"); \
	trap 'case "$$tmpdir" in */gradmesh-verify.*) rm -rf -- "$$tmpdir";; esac' EXIT; \
	echo "=== Building web_smoke (WebGPU) ==="; \
	cargo build --target wasm32-unknown-unknown --example web_smoke --features bevy/webgpu && \
	wasm-bindgen --no-typescript --target web --out-dir "$$tmpdir/webgpu" --out-name web_smoke "$${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/debug/examples/web_smoke.wasm" && \
	node scripts/verify_web.mjs smoke "$$tmpdir/webgpu" webgpu && \
	echo "=== Building web_smoke (WebGL2) ==="; \
	cargo build --target wasm32-unknown-unknown --example web_smoke && \
	wasm-bindgen --no-typescript --target web --out-dir "$$tmpdir/webgl2" --out-name web_smoke "$${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/debug/examples/web_smoke.wasm" && \
	node scripts/verify_web.mjs smoke "$$tmpdir/webgl2" webgl2

# Release target: sanity-checks all screenshots and packages them into a zip for GitHub Releases.
# Use this locally before uploading, and in CI to gate releases.
VERSION := $(shell grep '^version =' Cargo.toml | head -1 | sed 's/version = "\(.*\)"/\1/')

release-zip: screenshots
	@echo "=== Validating screenshots ==="
	@for f in screenshots/*.png; do \
		if [ -f "$$f" ]; then \
			if ! file "$$f" | grep -q "PNG"; then \
				echo "ERROR: $$f is not a valid PNG"; exit 1; \
			fi; \
		fi; \
	done
	@for f in screenshots/*.gif; do \
		if [ -f "$$f" ]; then \
			if ! file "$$f" | grep -q "GIF"; then \
				echo "ERROR: $$f is not a valid GIF"; exit 1; \
			fi; \
		fi; \
	done
	@count=$$(ls screenshots/*.png screenshots/*.gif 2>/dev/null | wc -l); \
	echo "Found $$count screenshot files"
	@rm -f screenshots-v$(VERSION).zip
	@cd screenshots && zip -r ../screenshots-v$(VERSION).zip *.png *.gif 2>/dev/null || \
		(cd screenshots && zip ../screenshots-v$(VERSION).zip *.png *.gif)
	@echo "Created screenshots-v$(VERSION).zip ($$(du -h ../screenshots-v$(VERSION).zip | cut -f1))"

release: release-zip
	@echo ""
	@echo "Upload to GitHub with:"
	@echo "  gh release create v$(VERSION) screenshots-v$(VERSION).zip --title 'v$(VERSION)' --notes '...'"
	@echo ""
	@echo "Or amend an existing release:"
	@echo "  gh release upload v$(VERSION) screenshots-v$(VERSION).zip --clobber"
