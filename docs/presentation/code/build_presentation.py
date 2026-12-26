"""
Build TrodesTrack presentation using python-pptx

Generates a 43-slide PowerPoint presentation for neuroscientists explaining
the TrodesTrack sensor-fusion tracking package.

Usage:
    uv run python docs/presentation/code/build_presentation.py

Output:
    docs/presentation/trodestrack_presentation.pptx
"""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

# Paths
SCRIPT_DIR = Path(__file__).parent
PRESENTATION_DIR = SCRIPT_DIR.parent
VISUALS_DIR = PRESENTATION_DIR / "visuals"
VIDEOS_DIR = PRESENTATION_DIR / "videos"
OUTPUT_FILE = PRESENTATION_DIR / "trodestrack_presentation.pptx"

# Color palette (from design specs)
COLORS = {
    "blue": RGBColor(46, 134, 171),  # #2E86AB - trust
    "orange": RGBColor(247, 127, 0),  # #F77F00 - energy
    "green": RGBColor(6, 167, 125),  # #06A77D - success
    "red": RGBColor(214, 40, 40),  # #D62828 - error
    "gray": RGBColor(108, 117, 125),  # #6C757D - neutral
    "black": RGBColor(0, 0, 0),
    "white": RGBColor(255, 255, 255),
}


class PresentationBuilder:
    """Build TrodesTrack presentation slide by slide"""

    def __init__(self):
        self.prs = Presentation()
        # Set slide size to 16:9
        self.prs.slide_width = Inches(10)
        self.prs.slide_height = Inches(5.625)

        # Grid system - all elements snap to these constants
        self.GRID = {
            # Margins (safe areas for projectors)
            "margin_top": Inches(0.5),
            "margin_bottom": Inches(0.5),
            "margin_left": Inches(0.5),
            "margin_right": Inches(0.5),
            # Title dimensions
            "title_height": Inches(0.6),
            "title_bottom_gap": Inches(0.2),  # Gap between title and content
            # Content area
            "content_left": Inches(0.5),
            "content_width": Inches(9),  # 10 - 0.5 left - 0.5 right
            # Spacing
            "element_gap": Inches(0.15),  # Gap between elements (image-caption, etc.)
            "column_gap": Inches(0.5),  # Gap between columns in two-column layout
            # Caption
            "caption_height": Inches(0.35),
        }

        # Calculated positions (derived from grid)
        self.GRID["title_bottom"] = (
            self.GRID["margin_top"]
            + self.GRID["title_height"]
            + self.GRID["title_bottom_gap"]
        )
        self.GRID["content_top"] = self.GRID["title_bottom"]
        self.GRID["content_max_height"] = (
            self.prs.slide_height
            - self.GRID["content_top"]
            - self.GRID["margin_bottom"]
        )

    def save(self, output_path):
        """Save presentation to file"""
        self.prs.save(output_path)
        print(f"✓ Saved: {output_path}")

    def add_title_slide(self, title, subtitle, author="", affiliation=""):
        """Add title slide (layout 0)"""
        slide_layout = self.prs.slide_layouts[0]  # Title slide
        slide = self.prs.slides.add_slide(slide_layout)

        # Title
        title_shape = slide.shapes.title
        title_shape.text = title
        self._format_text(title_shape, font_size=44, bold=True, color=COLORS["blue"])

        # Subtitle
        if slide.shapes.placeholders[1]:
            subtitle_shape = slide.shapes.placeholders[1]
            subtitle_text = subtitle
            if author:
                subtitle_text += f"\n\n{author}"
            if affiliation:
                subtitle_text += f"\n{affiliation}"
            subtitle_shape.text = subtitle_text
            self._format_text(subtitle_shape, font_size=28, color=COLORS["gray"])

        return slide

    def add_section_divider(self, section_title, section_number, total_sections=6):
        """Add section divider slide"""
        slide_layout = self.prs.slide_layouts[6]  # Blank
        slide = self.prs.slides.add_slide(slide_layout)

        # Background color (blue gradient effect)
        background = slide.background
        fill = background.fill
        fill.solid()
        fill.fore_color.rgb = COLORS["blue"]

        # Section number (large, top-left)
        section_num_box = slide.shapes.add_textbox(
            Inches(0.5), Inches(1), Inches(3), Inches(1.5)
        )
        section_num_frame = section_num_box.text_frame
        section_num_frame.text = f"Section {section_number}/{total_sections}"
        self._format_text(
            section_num_box, font_size=32, color=COLORS["white"], alpha=0.7
        )

        # Section title (centered, large)
        title_box = slide.shapes.add_textbox(Inches(1), Inches(2), Inches(8), Inches(2))
        title_frame = title_box.text_frame
        title_frame.text = section_title
        title_frame.word_wrap = True
        self._format_text(
            title_box,
            font_size=54,
            bold=True,
            color=COLORS["white"],
            align=PP_ALIGN.CENTER,
        )

        return slide

    def add_content_slide(
        self, title, bullets=None, image_path=None, notes="", layout="title_content"
    ):
        """Add content slide with title, bullets, and optional image

        Args:
            title: Slide title
            bullets: List of bullet points (strings)
            image_path: Path to image file (optional)
            notes: Speaker notes
            layout: "title_content", "title_only", "two_column"
        """
        if layout == "two_column":
            slide_layout = self.prs.slide_layouts[3]  # Two content
        elif layout == "title_only":
            slide_layout = self.prs.slide_layouts[5]  # Title only
        else:
            slide_layout = self.prs.slide_layouts[1]  # Title and content

        slide = self.prs.slides.add_slide(slide_layout)

        # Title - positioned using grid system
        title_shape = slide.shapes.title
        title_shape.text = title
        title_shape.top = self.GRID["margin_top"]
        title_shape.left = self.GRID["margin_left"]
        title_shape.width = self.GRID["content_width"]
        title_shape.height = self.GRID["title_height"]
        self._format_text(title_shape, font_size=36, bold=True, color=COLORS["blue"])

        # Content area dimensions - using grid system
        content_left = self.GRID["content_left"]
        content_top = self.GRID["content_top"]
        content_width = self.GRID["content_width"]
        content_height = self.GRID["content_max_height"]

        # If image provided, adjust layout
        if image_path:
            img_path = Path(image_path)
            if not img_path.is_absolute():
                img_path = VISUALS_DIR / img_path

            if img_path.exists():
                if bullets:
                    # Split: bullets on left, image on right with column gap
                    bullet_width = (content_width - self.GRID["column_gap"]) / 2
                    img_left = content_left + bullet_width + self.GRID["column_gap"]
                    img_width = bullet_width  # Equal columns
                else:
                    # Full-width image
                    img_left = content_left
                    img_width = content_width
                    bullet_width = 0

                # Add image
                try:
                    slide.shapes.add_picture(
                        str(img_path), img_left, content_top, width=img_width
                    )
                except Exception as e:
                    print(f"Warning: Could not add image {img_path}: {e}")
            else:
                print(f"Warning: Image not found: {img_path}")
                bullet_width = content_width
        else:
            bullet_width = content_width

        # Add bullets if provided
        if bullets and bullet_width > 0:
            text_box = slide.shapes.add_textbox(
                content_left, content_top, bullet_width, content_height
            )
            text_frame = text_box.text_frame
            text_frame.word_wrap = True

            # Enable auto-fit to prevent text overflow
            text_frame.auto_size = None  # Don't auto-resize the text box

            # Estimate appropriate font size based on content amount
            num_bullets = len(bullets)
            avg_bullet_length = sum(len(b) for b in bullets) / max(num_bullets, 1)

            # Adjust font size based on content density
            if num_bullets <= 4 and avg_bullet_length < 60:
                base_font_size = 24  # Standard
                spacing = 12
            elif num_bullets <= 6 and avg_bullet_length < 80:
                base_font_size = 22  # Slightly smaller
                spacing = 10
            elif num_bullets <= 8:
                base_font_size = 20  # Compact
                spacing = 8
            else:
                base_font_size = 18  # Very compact for many bullets
                spacing = 6

            for i, bullet_text in enumerate(bullets):
                p = text_frame.paragraphs[0] if i == 0 else text_frame.add_paragraph()

                # Detect indentation level from leading spaces
                indent_level = 0
                stripped_text = bullet_text.lstrip()
                if bullet_text.startswith("  "):
                    # Two spaces = level 1 indent
                    indent_level = 1
                    p.text = stripped_text
                    p.font.size = Pt(
                        base_font_size - 2
                    )  # Slightly smaller for sub-bullets
                else:
                    p.text = bullet_text
                    p.font.size = Pt(base_font_size)

                p.level = indent_level
                p.font.name = "Arial"
                p.font.color.rgb = COLORS["black"]
                p.space_before = Pt(spacing)
                p.space_after = Pt(spacing)

            # Warn if content might overflow
            total_chars = sum(len(b) for b in bullets)
            estimated_lines = sum(
                len(b) / 50 + 1 for b in bullets
            )  # ~50 chars per line
            if num_bullets > 8 or total_chars > 600 or estimated_lines > 15:
                print(
                    f"⚠️  Warning: Slide '{title}' has dense content "
                    f"({num_bullets} bullets, ~{estimated_lines:.0f} lines). "
                    "Consider splitting or using sub-bullets."
                )

        # Add speaker notes
        if notes:
            notes_slide = slide.notes_slide
            text_frame = notes_slide.notes_text_frame
            text_frame.text = notes

        return slide

    def add_full_image_slide(self, title, image_path, caption="", notes=""):
        """Add slide with large centered image and optional caption"""
        slide_layout = self.prs.slide_layouts[5]  # Title only
        slide = self.prs.slides.add_slide(slide_layout)

        # Title - positioned using grid system
        title_shape = slide.shapes.title
        title_shape.text = title
        title_shape.top = self.GRID["margin_top"]
        title_shape.left = self.GRID["margin_left"]
        title_shape.width = self.GRID["content_width"]
        title_shape.height = self.GRID["title_height"]
        self._format_text(title_shape, font_size=36, bold=True, color=COLORS["blue"])

        # Calculate available space for image using grid system
        img_top = self.GRID["content_top"]

        # If caption exists, reserve space for it at bottom
        if caption:
            available_height_for_image = (
                self.GRID["content_max_height"]
                - self.GRID["element_gap"]
                - self.GRID["caption_height"]
            )
            caption_top = (
                img_top + available_height_for_image + self.GRID["element_gap"]
            )
        else:
            # No caption: use all available content height
            available_height_for_image = self.GRID["content_max_height"]
            caption_top = None

        # Image (large, centered) - adjusted to start below title
        img_path = Path(image_path)
        if not img_path.is_absolute():
            img_path = VISUALS_DIR / img_path

        if img_path.exists():
            try:
                # Add image with calculated height
                pic = slide.shapes.add_picture(
                    str(img_path),
                    Inches(0.5),
                    img_top,
                    height=available_height_for_image,
                )

                # Center horizontally
                pic.left = int((self.prs.slide_width - pic.width) / 2)

            except Exception as e:
                print(f"Warning: Could not add image {img_path}: {e}")
        else:
            print(f"Warning: Image not found: {img_path}")

        # Caption (if provided) - positioned dynamically below image using grid
        if caption and caption_top:
            caption_box = slide.shapes.add_textbox(
                self.GRID["content_left"],
                caption_top,
                self.GRID["content_width"],
                self.GRID["caption_height"],
            )
            caption_frame = caption_box.text_frame
            caption_frame.text = caption
            self._format_text(
                caption_box,
                font_size=18,
                color=COLORS["gray"],
                align=PP_ALIGN.CENTER,
                italic=True,
            )

        # Speaker notes
        if notes:
            notes_slide = slide.notes_slide
            text_frame = notes_slide.notes_text_frame
            text_frame.text = notes

        return slide

    def _format_text(
        self,
        shape,
        font_size=24,
        bold=False,
        color=None,
        align=None,
        italic=False,
        alpha=1.0,
    ):
        """Apply text formatting to a shape"""
        text_frame = shape.text_frame

        for paragraph in text_frame.paragraphs:
            if align:
                paragraph.alignment = align

            for run in paragraph.runs:
                run.font.size = Pt(font_size)
                run.font.name = "Arial"
                run.font.bold = bold
                run.font.italic = italic

                if color:
                    run.font.color.rgb = color


def build_section_1_problem(builder):
    """Build Section 1: THE PROBLEM (Slides 1-8)"""

    # Slide 1: Title
    builder.add_title_slide(
        title="TrodesTrack: Sensor-Fusion Tracking for Behavioral Neuroscience",
        subtitle="Combining Camera + IMU for Robust 2D Position Tracking",
        author="",
        affiliation="",
    )

    # Slide 2: The Behavioral Tracking Challenge
    # (Originally a slide02_failure_modes.png illustration; the generator
    # was never landed, so this is a bulleted slide until a figure ships.)
    builder.add_content_slide(
        title="The Behavioral Tracking Challenge",
        bullets=[
            "Occlusion: rat near walls or under shelter loses LED visibility",
            "Reflections: mirrored arena surfaces produce phantom detections",
            "Motion blur: fast head turns smear LED centroids",
            "Dim lighting: low contrast lowers detection confidence",
            "Each failure corrupts place-cell mapping, decoding, and behavior scoring",
        ],
        notes="Neuroscience experiments rely on accurate tracking. Four common failure modes: LED occlusion (rat near wall), reflections from surfaces, motion blur during fast movements, and dim lighting reducing confidence. These failures corrupt analyses like place cells, trajectory decoding, and behavior scoring.",
    )

    # Slide 3: Real-World Consequences
    builder.add_full_image_slide(
        title="Real-World Consequences of Tracking Failures",
        image_path="slide03_trajectory_comparison.png",
        caption="Ground truth vs noisy camera observations with dropout gaps",
        notes="Left: Smooth ground truth trajectory. Right: Actual camera observations are noisy, have gaps during dropouts, and jumps when tracking fails. These artifacts contaminate downstream analyses: false neural correlates, biased velocity estimates, and unreliable behavior annotations.",
    )

    # Slide 4: Why Vision-Only Tracking Fails
    builder.add_content_slide(
        title="Why Vision-Only Tracking Fails",
        bullets=[
            "Camera limitations: 30 Hz, 2D only, line-of-sight required",
            "Occlusions: Rat near walls, corners, objects",
            "Reflections: Shiny surfaces, water ports, mirrors",
            "Motion blur: Fast movements exceed shutter speed",
            "Lighting variations: Shadows, LEDs too dim/bright",
            "Result: Gaps, jumps, outliers → Corrupted data",
        ],
        notes="Vision-only tracking has fundamental limitations. Cameras sample at 30 Hz, require line-of-sight, and are susceptible to environmental conditions. The result: gaps in data, sudden jumps when tracking recovers, and outliers that corrupt analyses. We need a complementary sensor.",
    )

    # Slide 5: Enter the IMU
    builder.add_content_slide(
        title="Enter the IMU (Inertial Measurement Unit)",
        bullets=[
            "Accelerometer: Measures specific force (m/s²)",
            "Gyroscope: Measures angular velocity (°/s)",
            "Advantages: 100+ Hz, always on, no occlusions",
            "Disadvantages: Drift, bias, gravity contamination",
            "Key insight: IMU fills gaps when camera fails!",
        ],
        notes="The IMU consists of accelerometers and gyroscopes mounted on the rat's headstage. It samples at 100+ Hz, always works (no occlusions), but has its own challenges: drift from bias accumulation and gravity contamination. The key insight: camera and IMU have complementary failure modes!",
    )

    # Slide 5A: Accelerometer Physics
    builder.add_full_image_slide(
        title="What Does an Accelerometer REALLY Measure?",
        image_path="slide05a_accelerometer_physics.png",
        caption="Specific force f = a - g (NOT acceleration!)",
        notes="Accelerometers measure specific force, not acceleration. At rest, they read +1g (not zero). In free fall, they read 0g (Einstein's equivalence principle). During motion, gravity contaminates X/Y axes when tilted. TrodesTrack assumes planar motion (2D) to avoid full tilt estimation.",
    )

    # Slide 5B: Gyroscope Physics
    builder.add_full_image_slide(
        title="What Does a Gyroscope REALLY Measure?",
        image_path="slide05b_gyroscope_physics.png",
        caption="Angular velocity → Integration gives heading → Bias causes unbounded drift",
        notes="Gyroscopes measure angular velocity (rotation rate). Integration gives heading: θ = θ₀ + ∫ω dt. Problem: Small bias (~1-5 °/s) accumulates unbounded. Without camera correction, heading drifts ±50° in 10 seconds! Kalman filter estimates bias in state vector to prevent drift.",
    )

    # Slide 5C: The Correction Challenge
    builder.add_full_image_slide(
        title="The Correction Challenge: 4 Fixes Needed",
        image_path="slide05c_bias_correction.png",
        caption="Left: Raw IMU integration drifts. Right: Kalman filter estimates biases → 10× lower error",
        notes="Four corrections needed: (1) Gravity removal (assume 2D), (2) Gyro bias estimation, (3) Accel bias estimation, (4) Frame alignment (IMU to body). Left panel shows raw integration drifting meters off course. Right panel shows Kalman filter estimating biases [b_gz, b_ax, b_ay] in state vector → reduces drift by 10×.",
    )

    # Slide 6: The Sensor Fusion Idea
    builder.add_content_slide(
        title="The Sensor Fusion Idea",
        bullets=[
            "Camera: Accurate, low-rate, fails during occlusions",
            "IMU: High-rate, always on, but drifts over time",
            "Sensor fusion: Combine both optimally!",
            "Camera corrects IMU drift",
            "IMU fills camera gaps",
            "Result: Best of both worlds",
        ],
        notes="Sensor fusion combines camera (accurate but sparse) with IMU (high-rate but drifts). Camera measurements correct IMU bias drift. IMU pre-integration fills gaps when camera fails. The Kalman filter is the mathematical framework that fuses these optimally under uncertainty.",
    )

    # Slide 7: What is TrodesTrack?
    builder.add_content_slide(
        title="What is TrodesTrack?",
        bullets=[
            "Python package for sensor-fusion rat tracking",
            "Inputs: NumPy arrays (LED positions + IMU samples); Trodes/DLC/SpikeGadgets loaders planned",
            "Algorithms: Extended Kalman Filter (EKF), Unscented Kalman Filter (UKF), RTS Smoother",
            "Outputs: Position, velocity, heading + uncertainty",
            "Key features: Bias estimation, outlier rejection, dropout tolerance",
            "Built with JAX: ≥10× realtime CPU floor (CI-tested), GPU-ready",
        ],
        notes="TrodesTrack is an open-source Python package. Today it consumes generic NumPy arrays (camera LED positions + IMU samples) — typical sources are Trodes LED CSV, DeepLabCut CSV, and SpikeGadgets IMU exports, but format-specific loaders are still on the roadmap. Implements EKF, UKF, and RTS smoothing with JAX. Throughput floor (≥10× realtime offline on CPU) is enforced by tests/benchmark/test_throughput.py; the reference run on an M-series Mac CPU under block-until-ready timing was ~38× realtime / ~0.41 ms per frame. Outputs full state [x, y, vx, vy, θ, biases] with uncertainty estimates (covariance matrices).",
    )

    # Slide 8: Quick Preview - Before & After
    builder.add_content_slide(
        title="Quick Preview: Before & After",
        bullets=[
            "Scenario: 1-second camera dropout (t = 2.5–3.5 s)",
            "Vision-only: Drift grows freely",
            "Sensor fusion: Bounded error",
            "Video shows: Split-screen comparison",
            "Left: Vision-only extrapolation",
            "Right: TrodesTrack sensor fusion",
        ],
        image_path=None,  # Video will be added manually
        notes="This video shows a 10-second session with a 1-second camera dropout (t = 2.5–3.5 s). Left: vision-only tracking extrapolates position and drifts. Right: TrodesTrack uses IMU pre-integration to maintain accuracy (enable_experimental_accel_translation, off by default because real heads tilt). Notice uncertainty grows during dropout (ellipses expand) and shrinks when camera returns. This is the core value proposition!",
    )
    # Note: Videos need to be added manually to PowerPoint after generation


def build_section_2_how_it_works(builder):
    """Build Section 2: HOW IT WORKS (Slides 9-18)"""

    # Slide 9: Section divider
    builder.add_section_divider("How It Works", section_number=2)

    # Slide 10: The Core Algorithm
    builder.add_content_slide(
        title="The Core Algorithm: Kalman Filtering",
        bullets=[
            "Two-step cycle: Predict → Update",
            "Predict: Use IMU to advance state forward in time",
            "Update: Use camera to correct prediction",
            "Handles uncertainty: Tracks confidence in estimates",
            "Optimal fusion: Weights sensors by their noise levels",
            "Mathematical framework for sensor fusion",
        ],
        notes="Kalman filtering is a recursive algorithm with two steps. Predict: Use motion model (IMU pre-integration) to forecast next state. Update: Use measurement model (camera observations) to correct prediction. The filter tracks uncertainty (covariance matrix P) and optimally weights sensors by their noise characteristics.",
    )

    # Slide 11: What We Track (State Vector)
    builder.add_content_slide(
        title="What We Track: The State Vector",
        bullets=[
            "State for a level sensor (mode 2d_cam_3d_imu, 10D):",
            "  [x, y, vₓ, vᵧ, vz, θ, b_gz, b_ax, b_ay, b_az]",
            "Position (x, y) m · velocity (vₓ, vᵧ, vz) m/s · heading θ rad",
            "Gyro bias b_gz · accel biases (b_ax, b_ay, b_az)",
            "Why biases? Prevent unbounded drift over time",
            "Other modes via state_mode: vision_only (5D), 2d_full (8D), 3d_quat (16D)",
        ],
        notes="TrodesTrack's 10D 2d_cam_3d_imu state vector is: [x, y, vx, vy, vz, θ, b_gz, b_ax, b_ay, b_az]. Position and velocity are obvious; vz is included for rearing detection. Heading θ tracks rat orientation in 2D. The key innovation: estimating IMU biases as part of the state — they drift slowly (random walk), and estimating them prevents unbounded integration error. Camera measurements provide the observability needed to correct biases. The default, 2d_cam_6dof_imu_orientation (14D), replaces the heading by a quaternion, because a sensor on the head tilts. Other state_mode choices: vision_only (5D, camera-only) for the simplest case, 2d_full (8D, 2D-IMU only) for sessions without vertical motion, and 3d_quat / 3d_cam_6dof_imu (16D, experimental) for full 3D pose with quaternion orientation.",
    )

    # Slide 12: The Predict Step (IMU Integration)
    builder.add_full_image_slide(
        title="The Predict Step: IMU Pre-Integration",
        image_path="slide12_imu_integration.png",
        caption="Between camera frames: integrate high-rate IMU (gyro, accel) to advance state",
        notes="Between camera frames (33 ms @ 30 Hz), multiple IMU samples arrive (100 Hz = 3-4 samples). The predict step integrates these: Δθ = ∫(ω_z - b_gz) dt for heading, Δv = ∫R(θ)(a - b_a) dt for velocity, Δx = v*Δt + 0.5*Δv*Δt for position. This pre-integration maintains state at IMU rate, ready for the next camera measurement.",
    )

    # Slide 13: The Update Step (Camera Correction)
    builder.add_content_slide(
        title="The Update Step: Camera Correction",
        bullets=[
            "Camera observes: LED positions (x, y) or DLC keypoints",
            "Innovation: y = z_obs - h(x̂) (observation - prediction)",
            "Kalman gain K: Weights innovation by uncertainty",
            "Update: x̂ ← x̂ + K·y (correct prediction)",
            "Update covariance: P ← (I - K·H)·P (reduce uncertainty)",
            "Result: State 'snaps' toward camera observation",
        ],
        notes="When a camera frame arrives, we compute innovation (difference between observed and predicted LED position). Kalman gain K determines how much to trust this innovation based on camera noise vs prediction uncertainty. State is corrected, and covariance shrinks. If camera is missing (occlusion), we skip the update and uncertainty grows.",
    )

    # Slide 14: Handling Uncertainty
    builder.add_full_image_slide(
        title="Handling Uncertainty: Covariance Evolution",
        image_path="slide14_uncertainty.png",
        caption="Ellipses show position uncertainty (covariance). Grows during dropout, shrinks when camera returns.",
        notes="The covariance matrix P encodes uncertainty in the state estimate. During IMU-only prediction, uncertainty grows (process noise). When camera measures, uncertainty shrinks (innovation). This figure shows covariance ellipses (±2σ) during a 5-second dropout. Green = camera active, red = dropout. Notice bounded growth (not unbounded) thanks to damping term in dynamics.",
    )

    # Slide 15: EKF vs UKF
    builder.add_content_slide(
        title="EKF vs UKF: When to Use Each",
        bullets=[
            "EKF (Extended Kalman Filter): Linearizes nonlinear dynamics",
            "UKF (Unscented Kalman Filter): Samples sigma points, no linearization",
            "EKF: Faster, good for mild nonlinearities",
            "UKF: Slower, better for strong nonlinearities",
            "TrodesTrack default: EKF (mean per-frame ≤33 ms over a 30-min session, batch lax.scan)",
            "UKF available for offline smoothing",
        ],
        notes="EKF linearizes the dynamics (Jacobians). UKF uses sigma points (deterministic sampling). For 2D tracking, nonlinearities are mild (heading rotation), so EKF works well. UKF is more accurate but 3× slower. TrodesTrack uses EKF by default for forward-only filtering. The PRD's ≤33 ms per-frame latency target is verified by tests/benchmark/test_throughput.py as an amortized mean over a 30-min batch lax.scan (necessary but not sufficient for true per-frame tail latency); the filter is not driven from a streaming per-frame ingest loop. UKF is available for offline smoothing where speed is less critical.",
    )

    # Slide 16: Offline Smoothing
    builder.add_full_image_slide(
        title="Offline Smoothing: Using Future Data",
        image_path="slide16_smoother_comparison.png",
        caption="RTS smoother (right) uses future camera frames to refine estimates during dropout",
        notes="Filters are causal (online): only use past data. Smoothers are acausal (offline): use future data too. RTS (Rauch-Tung-Striebel) smoother runs forward filter, then backward pass to incorporate future measurements. Result: Lower error during dropouts. Compare left (filter) vs right (smoother) during 5s dropout: smoother drift is 1 cm vs filter's 8 cm. Use smoothing for offline analysis when latency doesn't matter.",
    )

    # Slide 17: Robustness Features
    builder.add_content_slide(
        title="Robustness Features",
        bullets=[
            "Mahalanobis gating: Reject outliers beyond 3σ threshold",
            "Transient LED-swap mitigation: gating judges heading separately, rejects brief swaps",
            "Confidence scaling: Weight camera by DLC confidence",
            "Bias estimation: Adapt to slowly changing IMU characteristics",
            "Arena bounds: Soft constraint to stay within known region",
            "Damping: Exponential decay prevents velocity explosion during dropout",
        ],
        notes="TrodesTrack includes multiple robustness mechanisms. Mahalanobis gating rejects outliers (e.g., reflections) beyond χ² threshold. Brief LED swaps are ignored because gating judges the heading separately from the position; persistent (sustained) front/back swaps can be corrected before filtering with LED identity correction, while all-session global reversals require an initial-state prior. DLC confidence scales measurement noise (low confidence → high noise). Bias estimation adapts to IMU drift. Arena bounds provide soft constraints. Velocity damping (λ term) prevents unbounded growth during long dropouts.",
    )

    # Slide 18: The 9-Panel Diagnostic Video
    # (Originally a slide18_diagnostic_panel.png illustration; the generator
    # was never landed. Replace with a bulleted layout description until a
    # captured frame from create_diagnostic_video is available.)
    builder.add_content_slide(
        title="The 9-Panel Diagnostic Video",
        bullets=[
            "Top row:    arena view · gyro time series · accelerometer time series",
            "Middle row: camera status · position error · velocity error",
            "Bottom row: heading error · NEES (filter consistency) · bias estimates",
            "Generated by trodestrack.viz.video.create_diagnostic_video(...)",
        ],
        notes="TrodesTrack generates 9-panel diagnostic videos for quality assurance. Top row: arena view, gyro, accel. Middle row: camera status, position error, velocity error. Bottom row: heading error, NEES (consistency), bias estimates. This comprehensive view lets you diagnose tracking failures, tune filter parameters, and verify results before analysis.",
    )


def build_section_3_features(builder):
    """Build Section 3: FEATURES & CAPABILITIES (Slides 19-25)"""

    # Slide 19: Section divider
    builder.add_section_divider("Features & Capabilities", section_number=3)

    # Slide 20: Synthetic Data Simulator
    builder.add_content_slide(
        title="Synthetic Data Simulator",
        bullets=[
            "Test algorithms without collecting real data",
            "simulate_rat_imu(): Generate realistic trajectories",
            "Includes: IMU noise, camera dropout, LED swaps, reflections",
            "Ground truth available: Evaluate RMSE, NEES",
            "Reproducible: Fixed random seeds for CI/CD",
            "Example: 30-line script generates benchmark",
        ],
        notes="TrodesTrack includes a high-fidelity simulator. simulate_rat_imu() generates synthetic sessions with realistic IMU noise (SpikeGadgets specs), camera dropout, LED swaps, and reflections. Ground truth is available for computing error metrics (RMSE, NEES). Fixed seeds ensure reproducibility. This enables test-driven development and algorithm validation before deploying on real data.",
    )

    # Slide 21: Quality Assurance Metrics
    builder.add_full_image_slide(
        title="Quality Assurance Metrics",
        image_path="slide21_nees_histogram.png",
        caption="NEES (Normalized Estimation Error Squared) vs χ² theoretical distribution",
        notes="NEES measures filter consistency: Does uncertainty (covariance) match actual errors? Ideal NEES = number of measurable DOF (5 for position + heading when camera active). Histogram shows distribution: mean ~5.8, within 95% confidence interval (green band). Overconfident filter → NEES too high. Underconfident → NEES too low. Use NEES to tune process/measurement noise parameters.",
    )

    # Slide 22: Automated QA Reports
    builder.add_content_slide(
        title="Automated QA Reports",
        bullets=[
            "9 metrics tracked: Position RMSE, velocity RMSE, heading error, NEES, dropout drift, etc.",
            "PDF report generated automatically",
            "Includes: Trajectory plots, error time series, NEES histogram, bias traces",
            "Pass/fail thresholds: RMSE ≤2 cm, velocity ≤10 cm/s, heading ≤7°, drift ≤3.5 m @ 5s",
            "CI integration: Prevents regressions",
            "Example: 5-minute session → 8-page report",
        ],
        notes="TrodesTrack auto-generates comprehensive QA reports. 9 metrics are computed and compared to acceptance thresholds (from PRD). PDF includes trajectory overlays, error time series, NEES histogram, and bias traces. This enables systematic tuning and prevents regressions. CI runs these on every commit. Real data can also be processed if hand-labeled ground truth is available.",
    )

    # Slide 23: Flexible State Tracking Modes
    builder.add_content_slide(
        title="Flexible State Tracking Modes",
        bullets=[
            "vision_only: [x, y, vx, vy, θ] — 5D, camera only, no IMU biases",
            "2d_full: [x, y, vx, vy, θ, b_gz, b_ax, b_ay] — 8D, 2D camera + 2D IMU",
            "2d_cam_3d_imu: 10D, 2D camera + 3D IMU (level sensor; adds vz, b_az for rearing)",
            "2d_cam_6dof_imu_orientation: 14D, quaternion orientation + 2D camera (default)",
            "3d_euler / 3d_quat / 3d_cam_6dof_imu: 15-16D, full 3D pose",
            "Switch by setting EKFConfig(state_mode=...); see docs/user-guide/state-layouts.md",
        ],
        notes='TrodesTrack supports multiple state layouts via the registry in trodestrack.models.state_layout (see get_layout()). The shipped layouts are vision_only (5D, camera-only), 2d_full (8D), 2d_cam_3d_imu (10D, for a level sensor — includes vz / b_az for rearing detection), 2d_cam_6dof_imu_orientation (14D, the default — quaternion orientation with a 2D camera), 3d_euler (15D), and 3d_quat (16D). The experimental ``extended_kalman_filter_3d`` entry point requires state_mode="3d_cam_6dof_imu" (16D, same vector layout as 3d_quat) — 3d_euler / 3d_quat are EKF-compatible state vectors but do not flow through the 3D-camera filter directly. Choose a layout by passing state_mode to EKFConfig / UKFConfig; the user-guide page docs/user-guide/state-layouts.md has the per-mode index tables.',
    )

    # Slide 24: Performance & Scalability
    builder.add_content_slide(
        title="Performance & Scalability",
        bullets=[
            "CPU floor (CI-tested): ≥10× realtime offline on a 30-min session",
            "CPU reference (M-series Mac, block-until-ready): ~38× realtime / ~0.41 ms per frame",
            "GPU support: same code, just change device (re-measure on your hardware before quoting)",
            "Memory efficient: O(n) scaling, ~100 MB for 30-min session",
            "Batch processing: Parallelize across sessions",
            "Forward-only EKF mean per-frame ≤33 ms over a 30-min session (amortized batch lax.scan; NOT per-frame streaming)",
            "JAX JIT compilation: First run slow, subsequent runs fast",
        ],
        notes="TrodesTrack is highly optimized using JAX. The throughput floor (≥10× realtime offline on CPU) is enforced by tests/benchmark/test_throughput.py with block-until-ready timing; the reference run on an M-series Mac CPU was ~38× realtime / ~0.41 ms per frame. Absolute throughput is hardware-dependent, so re-measure on your target backend before quoting numbers. The codebase has no thread/core pinning, so calling this 'single core' would be unsupported; describe it simply as 'CPU'. GPU acceleration is supported via JAX's standard device-placement story but no first-party GPU benchmark is shipped today. Memory scales linearly O(n). Batch processing across sessions is embarrassingly parallel. The PRD's ≤33 ms-per-frame target is verified by tests/benchmark/test_throughput.py as the amortized mean (total / num_frames over a single 30-min batch lax.scan), which is necessary but not sufficient for tail / p99 per-frame latency — there is no streaming per-frame ingest harness today, so this is a throughput-style proxy for the forward-only 'trodestrack filter' CLI rather than a real-time guarantee. JAX JIT compilation adds ~10s overhead on first run, then subsequent runs are instant.",
    )

    # Slide 25: Real Data Support
    builder.add_content_slide(
        title="Real Data Support (Status)",
        bullets=[
            "Today: generic NumPy array inputs (timestamps + LED positions + IMU)",
            "CLI: ``trodestrack filter`` / ``smooth`` / ``report`` (text + .npy I/O)",
            "Diagnostic videos: MP4 via ``trodestrack.viz.video``",
            "Planned: native loaders for Trodes LED CSV, DeepLabCut CSV, SpikeGadgets MDA/REC",
            "Planned: homography calibration tool, Parquet/HDF5 outputs, fetch_example() demo data",
            "User pipeline today: convert to NumPy arrays, then call the filters / CLIs",
        ],
        notes="TrodesTrack today consumes generic NumPy arrays for IMU + camera inputs and ships a CLI ('trodestrack filter / smooth / report') that reads text files (.txt for filter outputs and .npy for QA inputs). Diagnostic videos render via the trodestrack.viz.video module. Format-specific loaders for Trodes LED CSV, DeepLabCut CSV, and SpikeGadgets MDA/REC, a homography calibration tool, Parquet/HDF5 outputs, and a fetch_example() demo helper are planned (see README.md 'In Progress'). Until they ship, users convert their own data to NumPy arrays and call the filter or CLI directly.",
    )


def build_section_4_getting_started(builder):
    """Build Section 4: GETTING STARTED (Slides 26-32)"""

    # Slide 26: Section divider
    builder.add_section_divider("Getting Started", section_number=4)

    # Slide 27: Installation
    builder.add_content_slide(
        title="Installation",
        bullets=[
            "Requirements: Python ≥3.11, JAX ≥0.4",
            "Install: git clone + uv sync",
            "Package manager: uv (fast, modern)",
            "Dependencies: numpy, scipy, jax, matplotlib",
            "Optional: GPU support (jax[cuda])",
            "Time: ~2 minutes on fresh machine",
        ],
        notes="Installation is straightforward. Clone the repo, run 'uv sync' to install dependencies. TrodesTrack uses uv for package management (faster than pip/conda). Core deps: numpy, scipy, jax, matplotlib. For GPU support, install jax[cuda]. Full installation takes ~2 minutes on a fresh machine. Verified on Linux, macOS, Windows (WSL).",
    )

    # Slide 28: Learning Path
    builder.add_content_slide(
        title="Learning Path: 9 Examples",
        bullets=[
            "01-02: Simple simulations + realistic IMU (analytic + SpikeGadgets)",
            "03 / 03b: EKF basics + plot-utility patterns",
            "04: UKF vs EKF comparison (verdict: start with EKF)",
            "05-06: Dropout robustness for EKF and UKF",
            "07: RTS / IEKS smoothing for offline analysis",
            "08: QA report generation (PDF with NEES diagnostics)",
            "",
            "📚 Estimated time: 2-3 hours to complete all examples",
            "🚀 Each example runs in <1 minute",
        ],
        notes="TrodesTrack includes 9 progressive examples in the examples/ folder (01, 02, 03, 03b, 04, 05, 06, 07, 08). Start with simple simulations and a realistic IMU walkthrough (01-02), then EKF basics on synthetic data (03) and dimension-agnostic plot utilities (03b). Example 04 compares EKF vs UKF. Examples 05 and 06 stress-test EKF and UKF under camera dropout. Example 07 demonstrates RTS / IEKS smoothing. Example 08 generates a full QA PDF. Real-data ingestion loaders, homography calibration, and end-to-end pipeline examples are planned but not yet shipped. Each example is self-contained and runnable in <1 minute. Total learning time: 2-3 hours.",
    )

    # Slide 29: Decision Tree: Which Filter?
    builder.add_content_slide(
        title="Decision Tree: Which Filter to Use?",
        bullets=[
            "Forward-only (no future-frame dependence)? → Use EKF",
            "Strong nonlinearities? → Use UKF (offline only)",
            "Offline analysis + max accuracy? → Use RTS smoother",
            "Iterative refinement? → Use IEKS (iterated EKF smoother)",
            "Unsure? → Start with EKF (default)",
            "All filters have identical API: just swap config",
        ],
        notes="Decision tree for choosing filter. Forward-only / no-lookahead use → EKF (fastest; this is what the trodestrack filter CLI runs as a batch over complete files — not a streaming per-frame ingest). Strong nonlinearities (e.g., 3D rotations) → UKF. Offline analysis + max accuracy → RTS smoother. Iterative refinement → IEKS, exposed today as ``rts_smoother(..., num_iter=N)`` and as the ``--num-iter`` flag on ``trodestrack smooth``; example 07 demonstrates ``num_iter=2``. When unsure, start with EKF (default, works for 95% of cases). All filters share identical API (filter config object + same input arrays), so switching is trivial.",
    )

    # Slide 30: When to Use TrodesTrack
    builder.add_content_slide(
        title="When to Use TrodesTrack",
        bullets=[
            "✅ BEST FOR:",
            "  • SpikeGadgets IMU + camera tracking",
            "  • 2D planar mazes with occlusions/dropouts",
            "  • High accuracy needs (RMSE <2 cm)",
            "",
            "❌ NOT RECOMMENDED FOR:",
            "  • Production 3D tracking (3D EKF is experimental)",
            "  • Closed-loop / per-frame streaming (no streaming ingest API today)",
        ],
        notes="TrodesTrack is ideal for: SpikeGadgets IMU + camera setups, 2D planar tracking, high accuracy requirements, long sessions with occlusions. Python-based. NOT recommended for: production 3D tracking (the extended_kalman_filter_3d entry point exists today but is experimental — 2D is the supported path); closed-loop / per-frame streaming (the trodestrack filter CLI is forward-only batch over complete files, not a streaming ingest harness — there is no per-frame ingest API today, so closed-loop is unsupported regardless of latency); non-planar arenas (assumes flat surface). For production 3D, use top-down projection. For closed-loop, consider simpler trackers or specialized hardware.",
    )

    # Slide 31: Troubleshooting Common Issues
    builder.add_content_slide(
        title="Troubleshooting Common Issues",
        bullets=[
            "Drift during dropout → Increase process noise or add damping",
            "Jumpy estimates → Decrease measurement noise or use gating",
            "Heading flips → Check LED spacing, enable swap resolution",
            "NEES too high → Filter overconfident, increase process noise",
            "NEES too low → Filter underconfident, decrease process noise",
            "Slow performance → Enable JAX JIT, check for Python loops",
            "See TUNING.md for detailed parameter guide",
        ],
        notes="Common issues and fixes. Excessive drift → increase process noise (Q) or damping (λ). Jumpy estimates → decrease camera noise (R) or tighten gating threshold. Heading flips → verify LED spacing parameter, enable swap resolution. NEES out of range → tune Q/R to match actual noise. Slow performance → ensure JAX JIT is enabled. Full troubleshooting guide in TUNING.md with NEES-based diagnostics.",
    )

    # Slide 32: Resources & Support
    builder.add_content_slide(
        title="Resources & Support",
        bullets=[
            "GitHub: github.com/edeno/trodestrack",
            "Documentation: README.md, API reference, examples/",
            "Guides: TUNING.md (parameter tuning), TROUBLESHOOTING.md",
            "Issues: Report bugs via GitHub Issues",
            "PRD: Full technical specification (.claude/docs/PRD.md)",
            "Contact: eric.denovellis@ucsf.edu",
        ],
        notes="All resources available on GitHub. README has quickstart guide. Examples folder has 9 progressive tutorials (01-08 plus 03b). TUNING.md explains NEES-based parameter selection. TROUBLESHOOTING.md covers common failure modes. The mathematical specification lives in the implementation plans under docs/plans/. Report bugs via GitHub Issues. Contact Eric Denovellis for questions or collaboration.",
    )


def build_section_5_advanced(builder):
    """Build Section 5: ADVANCED TOPICS (Slides 33-36)"""

    # Slide 33: Section divider
    builder.add_section_divider("Advanced Topics", section_number=5)

    # Slide 34: Under the Hood: JAX Implementation
    builder.add_content_slide(
        title="Under the Hood: JAX Implementation",
        bullets=[
            "JAX: NumPy + JIT compilation + autograd + GPU",
            "jax.lax.scan: Efficient loop fusion for filtering",
            "Pure functions: No side effects, enables parallelization",
            "XLA compilation: First run slow (~10s), then instant",
            "Speedup vs pure Python: large but hardware-dependent — measure on your backend before quoting",
            "GPU: Same code runs on GPU via jax.device_put()",
        ],
        notes="TrodesTrack is built on JAX (Google's NumPy successor). jax.lax.scan fuses loops for efficient filtering. Pure functional design enables JIT compilation and parallelization. XLA backend compiles Python to machine code (first run slow, subsequent runs instant). The speedup vs pure Python loops is large but hardware-dependent and not pinned by any in-repo benchmark; quote a measured number from your own backend rather than a hard-coded multiplier. GPU support is trivial: same code, just change device. The JAX architecture is what makes the forward-only batch filter cheap to run end-to-end (mean per-frame ≤33 ms over a 30-min session on commodity CPU); it does NOT itself provide a streaming / per-frame ingest API — see slides 8-9 and the trodestrack filter CLI docs.",
    )

    # Slide 35: Extending to 3D
    builder.add_content_slide(
        title="Roadmap: Extending to 3D",
        bullets=[
            "Today (default): 14D 2d_cam_6dof_imu_orientation — 2D camera +",
            "  6-axis IMU, quaternion orientation",
            "Also today: 10D 2d_cam_3d_imu (level sensor, scalar yaw, vz) and",
            "  the experimental 16D 3d_cam_6dof_imu (full 3D pose, 6-DOF IMU,",
            "  3D camera observations)",
            "Future: validated 3D-camera datasets, RTS smoother in 3D mode,",
            "  magnetometer fusion, non-planar arenas",
        ],
        notes="Today's default is the 14D 2d_cam_6dof_imu_orientation layout: quaternion orientation with a 2D camera and a 6-axis IMU on the head. The 10D 2d_cam_3d_imu layout (scalar yaw, and vz / b_az for vertical motion like rearing) is for a level sensor. The 16D 3d_cam_6dof_imu layout (full 3D pose using extended_kalman_filter_3d with 3D camera observations and 6-DOF IMU) is shipped but experimental — see the tilt-orientation/3D-camera implementation plan in docs/plans/. Future work focuses on validating the 3D camera path against real datasets, finishing RTS smoothing in 3D, and integrating magnetometer fusion. The architecture is layout-driven, so adding a new state_mode is a registry edit rather than a refactor.",
    )

    # Slide 36: Custom Measurement Models
    builder.add_content_slide(
        title="Custom Measurement Models",
        bullets=[
            "Built-in: LED position, LED heading, velocity pseudo-measurement",
            "Protocol: Implement h(x) and H (Jacobian)",
            "Examples: ZUPT (zero velocity update), compass heading, arena bounds",
            "Plugin architecture: Swap measurement models without changing filter",
            "Composable: Combine multiple measurement types",
            "Source: src/trodestrack/models/sensors/ — protocols.py + concrete models",
        ],
        notes="TrodesTrack supports custom measurement models. Built-in models live under src/trodestrack/models/sensors/: camera_position.py (2D LED position), camera_position_3d.py (experimental 3D LED), heading_pseudo.py (heading from front/back LEDs), and zupt.py (zero-velocity update when stationary). The shared interface is defined in src/trodestrack/models/sensors/protocols.py — implement h(x) (measurement function) and H (Jacobian) following that protocol to add your own. Examples discussed in the talk: ZUPT (already shipped), compass heading (magnetometer, future), arena bounds (soft constraints). Plugin architecture allows swapping models without changing the filter core.",
    )


def build_section_6_conclusion(builder):
    """Build Section 6: CONCLUSION (Slides 37-40)"""

    # Slide 37: Section divider
    builder.add_section_divider("Conclusion", section_number=6)

    # Slide 38: Key Takeaways
    builder.add_content_slide(
        title="Key Takeaways",
        bullets=[
            "🎯 Sensor fusion (camera + IMU) >> vision-only",
            "🧮 Kalman filtering = optimal fusion framework",
            "⚙️ IMU bias estimation prevents unbounded drift",
            "📊 Accuracy: <2 cm RMSE, <3.5 m drift @ 5s",
            "⚡ Performance: ≥10× realtime offline floor (CI-tested), ~38× on M-series Mac CPU",
            "",
            "🚀 Start with Example 01 → real data in ~3 hours",
            "📖 Full documentation + 9 progressive examples",
        ],
        notes="Key takeaways for neuroscientists. Sensor fusion dramatically outperforms vision-only. Kalman filtering is the optimal framework for combining noisy sensors. IMU bias estimation is critical (not optional). Accelerometers measure specific force (gravity included), gyros drift unbounded. TrodesTrack meets strict accuracy targets: <2 cm RMSE, <3.5 m dropout drift. JAX provides extreme speed. Learning path: 9 examples, ~3 hours to competence.",
    )

    # Slide 39: Comparison to Alternatives
    builder.add_content_slide(
        title="Comparison to Alternatives",
        bullets=[
            "DeepLabCut alone: No IMU, dropout = data loss",
            "Trodes LEDs alone: Fast but no dropout tolerance",
            "Kalman smoothing (offline): Good but no real-time",
            "SLAM (RatSLAM): 3D mapping, overkill for 2D tracking",
            "TrodesTrack: 2D-specialized, sensor fusion, online + offline, open source",
            "Unique: Bias estimation + NEES-based tuning",
        ],
        notes="Comparison to alternatives. DeepLabCut: Excellent pose estimation but no IMU (dropout = data loss). Trodes LEDs: Fast centroid tracking but no dropout tolerance. Kalman smoothing (generic): Works offline but not real-time. SLAM (RatSLAM): 3D mapping for complex environments, overkill for simple 2D mazes. TrodesTrack: Specialized for 2D planar tracking, sensor fusion, both online and offline, open source. Unique features: IMU bias estimation and NEES-based diagnostics.",
    )

    # Slide 40: Future Directions
    builder.add_content_slide(
        title="Future Directions",
        bullets=[
            "3D pose estimation (roll, pitch, yaw)",
            "Magnetometer integration for absolute heading",
            "Multi-animal tracking (particle filter)",
            "Real-time closed-loop (reduce latency to <10 ms)",
            "Integration with spike sorting pipelines",
            "Cloud deployment (batch process 100s of sessions)",
            "Contributions welcome! github.com/edeno/trodestrack",
        ],
        notes="Future directions. 3D pose: Full 6-DOF tracking for non-planar behaviors. Magnetometer: Absolute heading without camera. Multi-animal: Particle filter for multiple rats. Real-time closed-loop: Reduce latency to <10 ms for VR applications. Spike sorting integration: Combine with Kilosort/Mountainsort for closed-loop analysis. Cloud deployment: Batch process large datasets. Contributions welcome via GitHub!",
    )

    # Slide 41: Thank You
    builder.add_content_slide(
        title="Thank You!",
        bullets=[
            "Questions?",
            "",
            "GitHub: github.com/edeno/trodestrack",
            "Email: eric.denovellis@ucsf.edu",
            "",
            "Try it: uv sync && uv run python examples/01_simple_simulations.py",
            "",
            "Slides + code: github.com/edeno/trodestrack/tree/master/docs/presentation",
        ],
        notes="Thank you for your attention! Questions welcome. Try TrodesTrack yourself: clone the repo, run 'uv sync', then 'uv run python examples/01_simple_simulations.py'. Full slides and generation code available in docs/presentation/ folder. Contributions and feedback welcome via GitHub Issues or email.",
    )

    # Slide 42: Acknowledgments (optional)
    builder.add_content_slide(
        title="Acknowledgments",
        bullets=[
            "SpikeGadgets: Hardware specifications and support",
            "JAX team (Google): High-performance numerical computing",
            "Trodes/DeepLabCut: Behavioral tracking software",
            "Neuroscience community: Feedback and testing",
            "Funding: [Add your funding sources here]",
        ],
        notes="Acknowledgments: SpikeGadgets for hardware specs and support. JAX team at Google for building an incredible numerical computing framework. Trodes and DeepLabCut teams for behavioral tracking software. Neuroscience community for feedback. [Add your specific funding sources and collaborators here].",
    )

    # Slide 43: Backup - References
    builder.add_content_slide(
        title="References & Further Reading",
        bullets=[
            "Kalman (1960): A New Approach to Linear Filtering",
            "Julier & Uhlmann (1997): Unscented Kalman Filter",
            "Rauch et al. (1965): RTS Smoothing Algorithm",
            "Bar-Shalom (1988): Tracking and Data Association",
            "Bradski et al. (2008): Learning OpenCV (homography)",
            "SpikeGadgets documentation: IMU specifications",
            "JAX documentation: jax.readthedocs.io",
        ],
        notes="Key references. Kalman 1960: Original Kalman filter paper. Julier & Uhlmann 1997: Unscented transform and UKF. Rauch 1965: RTS smoothing algorithm. Bar-Shalom 1988: Classic text on tracking and gating. Bradski 2008: OpenCV book, covers homography. SpikeGadgets docs: IMU specs and calibration. JAX docs: Full API reference and tutorials.",
    )


def main():
    """Main function to build presentation"""
    print("Building TrodesTrack presentation...")
    print()

    # Create builder
    builder = PresentationBuilder()

    # Build sections
    print("[1/6] Building Section 1: THE PROBLEM (slides 1-8)...")
    build_section_1_problem(builder)

    print("[2/6] Building Section 2: HOW IT WORKS (slides 9-18)...")
    build_section_2_how_it_works(builder)

    print("[3/6] Building Section 3: FEATURES & CAPABILITIES (slides 19-25)...")
    build_section_3_features(builder)

    print("[4/6] Building Section 4: GETTING STARTED (slides 26-32)...")
    build_section_4_getting_started(builder)

    print("[5/6] Building Section 5: ADVANCED TOPICS (slides 33-36)...")
    build_section_5_advanced(builder)

    print("[6/6] Building Section 6: CONCLUSION (slides 37-43)...")
    build_section_6_conclusion(builder)

    # Save presentation
    print()
    print("Saving presentation...")
    builder.save(OUTPUT_FILE)

    print()
    print("✅ Presentation complete!")
    print(f"   Slides: {len(builder.prs.slides)}")
    print(f"   Output: {OUTPUT_FILE}")
    print()
    print("Next steps:")
    print("  1. Open in PowerPoint/Keynote")
    print("  2. Add slide08_beforeafter.mp4 video manually to slide 8")
    print("  3. Review speaker notes")
    print("  4. Adjust fonts/colors if needed")
    print()
    print("To view:")
    print(f"  open {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
