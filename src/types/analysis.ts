/**
 * Type definitions for badminton video analysis
 */

export interface Keypoint {
  name: string
  x: number | null
  y: number | null
  confidence: number
}

export interface PlayerPosition {
  frame: number
  x: number
  y: number
}

export interface KeypointsFrame {
  frame: number
  keypoints: Keypoint[]
}

export interface PlayerMetrics {
  player_id: number
  total_distance: number // meters
  avg_speed: number // km/h
  max_speed: number // km/h
  positions: PlayerPosition[]
  keypoints_history: KeypointsFrame[]
}

export interface ShuttleMetrics {
  avg_speed: number // km/h
  max_speed: number // km/h
  shots_detected: number
  shot_speeds: number[]
}

export interface CourtKeypoint {
  name: string
  x: number
  y: number
  confidence: number
}

export interface CourtDimensions {
  width_meters: number
  length_meters: number
}

// Court keypoints from the 22-keypoint model
export interface CourtKeypoints22 {
  keypoints: number[][]  // [[x, y, confidence], ...] - 22 keypoints
  bbox?: number[] | null  // [x1, y1, x2, y2]
  confidence: number
}

/**
 * Manual 12-point court keypoints. Field names match the persisted shape
 * (`videos.manual_court_keypoints`) exactly so there is no remapping
 * between persistence and UI — every consumer imports this type.
 *
 * Each value is [x, y] in video-pixel coordinates.
 *
 * All 12 are required at the TypeScript layer because every UI entry
 * point (CourtSetup.vue, VideoPlayer.vue's in-player selector) always
 * produces the full set. Keypoints the user doesn't click still emit
 * [0, 0] rather than undefined. The persisted record may store the
 * non-corner fields as optional for forward-compat with old rows, but
 * when a record is read into this type we assume all 12 are present —
 * simpler than guarding every consumer against undefined.
 *
 * Anchor points:
 *   - 4 outer corners
 *   - 2 net intersections (used by the player-identity tracker to detect
 *     court-side violations against the real net line, not pixel-midline)
 *   - 4 service-line corners (near + far × left + right)
 *   - 2 center-line endpoints (for precise homography)
 */
export interface ExtendedCourtKeypoints {
  // 4 outer corners
  top_left: number[]
  top_right: number[]
  bottom_right: number[]
  bottom_left: number[]
  // Net intersections (left/right ends of the net line)
  net_left: number[]
  net_right: number[]
  // Short service line corners (near half + far half)
  service_line_near_left: number[]
  service_line_near_right: number[]
  service_line_far_left: number[]
  service_line_far_right: number[]
  // Center-line endpoints at the service lines
  center_near: number[]
  center_far: number[]
}

export interface CourtDetection {
  detected: boolean
  confidence: number
  keypoints: CourtKeypoint[]
  court_corners: number[][] | null
  court_dimensions: CourtDimensions
  regions?: CourtRegion[]  // For region model (8 zones)
  court_keypoints_22?: CourtKeypoints22 | null  // For keypoint model (22 keypoints)
  court_model_used?: string  // "region" or "keypoint"
}

// Court region from region-based detection
export interface CourtRegion {
  name: string
  class_id: number
  bbox: number[]  // [x1, y1, x2, y2]
  center: number[]  // [x, y]
  confidence: number
}

export interface CourtPosition {
  x: number | null
  y: number | null
  zone: string
  distance_to_net: number | null
}

// Pose types for player pose classification (from skeleton keypoint analysis)
export type PoseType =
  | 'standing'
  | 'ready'
  | 'serving'
  | 'smash'
  | 'overhead'
  | 'forehand'
  | 'backhand'
  | 'lunge'
  | 'jump'
  | 'recovery'
  | 'unknown'

// Trained pose/action classification types (from custom trained YOLO model)
// Classes: backhand-general, defense, lift, offense, serve, smash
export type TrainedPoseClass =
  | 'backhand-general'
  | 'defense'
  | 'lift'
  | 'offense'
  | 'serve'
  | 'smash'
  | 'unknown'

// Pose classification result from custom trained model
export interface PoseClassificationResult {
  class_name: TrainedPoseClass  // Class name from the trained YOLO model
  confidence: number
  class_id?: number
  bbox?: {
    x: number
    y: number
    width: number
    height: number
  } | null
}

// Body angles for pose analysis
export interface BodyAngles {
  left_elbow: number | null
  right_elbow: number | null
  left_shoulder: number | null
  right_shoulder: number | null
  left_knee: number | null
  right_knee: number | null
  left_hip: number | null
  right_hip: number | null
  torso_lean: number | null
}

// Player pose information
export interface PlayerPose {
  pose_type: PoseType
  confidence: number
  body_angles?: BodyAngles | null
}

export interface FramePlayer {
  player_id: number
  keypoints: Keypoint[]
  center: { x: number; y: number }
  current_speed: number
  court_position?: CourtPosition | null
  pose?: PlayerPose | null
}

export interface BoundingBoxDetection {
  class: string
  confidence: number
  x: number
  y: number
  width: number
  height: number
  class_id: number
  detection_id: string | null
  // Canonical player_id (0 or 1) set by the backend when this bbox comes
  // from the player pipeline. Absent on pre-feature analyses and on
  // non-player detections (shuttlecocks, rackets, other).
  player_id?: number | null
}

export interface BadmintonDetections {
  frame: number
  players: BoundingBoxDetection[]
  shuttlecocks: BoundingBoxDetection[]
  rackets: BoundingBoxDetection[]
  other: BoundingBoxDetection[]
}

export interface SkeletonFrame {
  frame: number
  timestamp: number
  players: FramePlayer[]
  court_detected?: boolean
  badminton_detections?: BadmintonDetections | null
  pose_classifications?: PoseClassificationResult[] | null  // Custom trained pose/action classifications
  shuttle_position?: { x: number; y: number; source?: 'tracknet' | 'yolo' } | null
  shuttle_speed_kmh?: number | null
}

// Shot type classification
export type ShotType = 'smash' | 'clear' | 'drop' | 'drive' | 'net_shot' | 'lob' | 'serve' | 'unknown'

// Player zone coverage
export interface ZoneCoverage {
  front: number  // percentage
  mid: number
  back: number
  left: number
  center: number
  right: number
}

// Player zone analytics
export interface PlayerZoneAnalytics {
  zone_coverage: ZoneCoverage
  avg_distance_to_net_m: number
  heatmap: number[][]  // 2D grid of position frequency (normalized 0-1)
  position_count: number
}

// All player analytics
export interface PlayersZoneAnalytics {
  [playerId: string]: PlayerZoneAnalytics
}

// Backend rally detection result (shot-gap algorithm on server-side TrackNet data)
export interface BackendRally {
  id: number
  start_frame: number
  end_frame: number
  start_timestamp: number
  end_timestamp: number
  duration_seconds: number
}

export interface AnalysisResult {
  video_id: string
  video_width?: number
  video_height?: number
  shuttle_positions?: Phase1Results['shuttle_positions']
  duration: number // seconds
  fps: number
  total_frames: number
  processed_frames: number
  players: PlayerMetrics[]
  shuttle: ShuttleMetrics | null
  skeleton_data: SkeletonFrame[]
  court_detection: CourtDetection | null
  player_zone_analytics?: PlayersZoneAnalytics | null
  rallies?: BackendRally[] | null
}

/**
 * Which Phase 1 shuttle pipeline processes a video.
 * Mirrors videos.pipeline_variant (migration 0006).
 */
export type PipelineVariant = 'legacy' | 'gb_fusion'

export interface UploadResponse {
  video_id: string
  filename: string
  size: number
  status: string
  /** User-supplied match name, set at upload. Null when left blank. */
  title: string | null
}

export interface AnalyzeResponse {
  video_id: string
  status: string
  result: AnalysisResult
}

export interface ProgressUpdate {
  type: 'progress' | 'pong' | 'log'
  progress?: number
  frame?: number
  total_frames?: number
  // Log message fields (when type === 'log')
  message?: string
  level?: LogLevel
  category?: LogCategory
  timestamp?: number
}

// Log levels for processing log messages
export type LogLevel = 'info' | 'success' | 'warning' | 'error' | 'debug'

// Log categories for grouping messages
export type LogCategory = 'processing' | 'detection' | 'model' | 'court' | 'modal'

// Processing log entry
export interface ProcessingLog {
  id: number
  message: string
  level: LogLevel
  category: LogCategory
  timestamp: number
  phase?: 'phase1' | 'phase2' | null
}

// Court detection model types
export type CourtModelType = 'region' | 'keypoint'

export interface AnalysisConfig {
  fps_sample_rate: number
  confidence_threshold: number
  track_shuttle: boolean
  calculate_speeds: boolean
  detect_court?: boolean
  court_detection_interval?: number
  court_model?: CourtModelType  // "region" (bounding box) or "keypoint" (22 keypoints)
}

// Skeleton connection indices for drawing
export const SKELETON_CONNECTIONS: [number, number][] = [
  [0, 1], [0, 2], [1, 3], [2, 4],  // Face
  [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],  // Arms
  [5, 11], [6, 12], [11, 12],  // Torso
  [11, 13], [13, 15], [12, 14], [14, 16]  // Legs
]

export const PLAYER_COLORS = [
  '#FF6B6B', // Red
  '#4ECDC4', // Cyan
  '#45B7D1', // Blue
  '#96CEB4', // Green
]

// Pose type colors for visualization
export const POSE_TYPE_COLORS: Record<PoseType, string> = {
  standing: '#A0AEC0',   // Gray - neutral
  ready: '#48BB78',      // Green - prepared
  serving: '#ECC94B',    // Yellow - start
  smash: '#F56565',      // Red - aggressive
  overhead: '#ED8936',   // Orange - high reach
  forehand: '#4299E1',   // Blue - lateral
  backhand: '#9F7AEA',   // Purple - lateral
  lunge: '#38B2AC',      // Teal - movement
  jump: '#F687B3',       // Pink - aerial
  recovery: '#68D391',   // Light green - reset
  unknown: '#718096',    // Dark gray
}

// Pose type display names
export const POSE_TYPE_NAMES: Record<PoseType, string> = {
  standing: 'Standing',
  ready: 'Ready Position',
  serving: 'Serving',
  smash: 'Smash',
  overhead: 'Overhead',
  forehand: 'Forehand',
  backhand: 'Backhand',
  lunge: 'Lunge',
  jump: 'Jump',
  recovery: 'Recovery',
  unknown: 'Unknown',
}

// Pose type icons (emoji)
export const POSE_TYPE_ICONS: Record<PoseType, string> = {
  standing: '🧍',
  ready: '🏸',
  serving: '🎯',
  smash: '💥',
  overhead: '🙌',
  forehand: '👉',
  backhand: '👈',
  lunge: '🦵',
  jump: '🦘',
  recovery: '🔄',
  unknown: '❓',
}

// =============================================================================
// TRAINED POSE CLASSIFICATION COLORS/NAMES/ICONS
// =============================================================================

// Colors for trained pose classification model
export const TRAINED_POSE_COLORS: Record<TrainedPoseClass, string> = {
  'backhand-general': '#9F7AEA', // Purple - backhand strokes
  'defense': '#48BB78',          // Green - defensive stance
  'lift': '#38B2AC',             // Teal - lifting shot
  'offense': '#F56565',          // Red - offensive position
  'serve': '#ECC94B',            // Yellow - service action
  'smash': '#ED8936',            // Orange - smash attack
  'unknown': '#718096',          // Gray
}

// Display names for trained pose classes
export const TRAINED_POSE_NAMES: Record<TrainedPoseClass, string> = {
  'backhand-general': 'Backhand',
  'defense': 'Defense',
  'lift': 'Lift',
  'offense': 'Offense',
  'serve': 'Serve',
  'smash': 'Smash',
  'unknown': 'Unknown',
}

// Icons for trained pose classes
export const TRAINED_POSE_ICONS: Record<TrainedPoseClass, string> = {
  'backhand-general': '🔙',
  'defense': '🛡️',
  'lift': '⬆️',
  'offense': '⚔️',
  'serve': '🎯',
  'smash': '💥',
  'unknown': '❓',
}

// Standard badminton court dimensions (in meters)
export const COURT_DIMENSIONS = {
  length: 13.4,              // Full court length
  width_doubles: 6.1,        // Doubles court width
  width_singles: 5.18,       // Singles court width
  service_line: 1.98,        // Distance from net to short service line
  back_boundary_service: 0.76, // Distance from back line to long service line (doubles)
  net_height_center: 1.524,  // Net height at center
  net_height_posts: 1.55,    // Net height at posts
} as const

// =============================================================================
// SPEED ANALYTICS TYPES
// =============================================================================

// Speed zone classification
export type SpeedZone = 'standing' | 'walking' | 'jogging' | 'running' | 'sprinting' | 'explosive'

// Speed zone thresholds (m/s)
export const SPEED_ZONE_THRESHOLDS: Record<SpeedZone, { min: number; max: number | null }> = {
  standing: { min: 0.0, max: 0.5 },
  walking: { min: 0.5, max: 1.5 },
  jogging: { min: 1.5, max: 3.5 },
  running: { min: 3.5, max: 5.5 },
  sprinting: { min: 5.5, max: 7.5 },
  explosive: { min: 7.5, max: null },  // null = infinity
}

// Speed zone colors for visualization
export const SPEED_ZONE_COLORS: Record<SpeedZone, string> = {
  standing: '#94A3B8',   // Slate gray
  walking: '#22C55E',    // Green
  jogging: '#3B82F6',    // Blue
  running: '#F59E0B',    // Amber
  sprinting: '#EF4444',  // Red
  explosive: '#9333EA',  // Purple
}

// Speed zone display names
export const SPEED_ZONE_NAMES: Record<SpeedZone, string> = {
  standing: 'Standing',
  walking: 'Walking',
  jogging: 'Jogging',
  running: 'Running',
  sprinting: 'Sprinting',
  explosive: 'Explosive',
}

// Single speed data point
export interface SpeedDataPoint {
  frame: number
  timestamp: number
  speed_mps: number
  speed_kmh: number
  zone: SpeedZone
  zone_color: string
  position?: { x: number; y: number }
  court_position?: { x: number | null; y: number | null } | null
  smoothed: boolean
}

// Player speed statistics
export interface PlayerSpeedStats {
  player_id: number
  current: {
    speed_mps: number
    speed_kmh: number
    zone: SpeedZone
    zone_color: string
  }
  max: {
    speed_mps: number
    speed_kmh: number
  }
  avg: {
    speed_mps: number
    speed_kmh: number
  }
  total_distance_m: number
  zone_distribution: Record<SpeedZone, number>  // percentage per zone
}

// Speed graph data for a single player
export interface PlayerSpeedData {
  window_data: SpeedDataPoint[]  // Sliding window for real-time display
  full_history: SpeedDataPoint[]  // Complete history for post-match analysis
}

// Zone threshold information
export interface ZoneThreshold {
  zone: SpeedZone
  min_mps: number
  max_mps: number | null
  min_kmh: number
  max_kmh: number | null
  color: string
}

// Time range for graph X-axis
export interface TimeRange {
  min: number
  max: number
}

// Complete speed graph data from API
export interface SpeedGraphData {
  players: Record<number, PlayerSpeedData>
  statistics: Record<number, PlayerSpeedStats>
  zone_thresholds: ZoneThreshold[]
  time_range: TimeRange | null
  window_seconds: number
  fps: number
}

// Speed API response
export interface SpeedApiResponse {
  video_id: string
  fps: number
  speed_data: SpeedGraphData
  status: string
}

// Speed timeline data (optimized for charts)
export interface SpeedTimelinePlayer {
  frames: number[]
  timestamps: number[]
  speeds_mps: number[]
  speeds_kmh: number[]
  zones: SpeedZone[]
  stats?: {
    max_mps: number
    max_kmh: number
    avg_mps: number
    avg_kmh: number
    data_points: number
  }
}

// Timeline API response
export interface SpeedTimelineResponse {
  video_id: string
  frame_range: {
    start: number | null
    end: number | null
    total_frames: number
  }
  sample_rate: number
  fps: number
  players: Record<number, SpeedTimelinePlayer>
  zone_colors: Record<SpeedZone, string>
  status: string
}

// Player colors for speed graph
export const PLAYER_SPEED_COLORS = [
  '#3B82F6',  // Player 1 - Blue
  '#EF4444',  // Player 2 - Red
  '#22C55E',  // Player 3 - Green (if more players)
  '#F59E0B',  // Player 4 - Amber
]

// =============================================================================
// ADVANCED ANALYTICS TYPES
// =============================================================================

// --- Rally Segmentation ---
export interface Rally {
  id: number
  startFrame: number
  endFrame: number
  startTimestamp: number
  endTimestamp: number
  durationSeconds: number
  shotCount: number
  shots: RallyShot[]
  winner: number | null  // player_id or null if unknown
}

export interface RallyShot {
  frame: number
  timestamp: number
  playerId: number
  shotType: ShotType | TrainedPoseClass | string
  shuttlePosition: { x: number; y: number } | null
  playerPosition: { x: number; y: number }
}

// --- Per-Rally Speed Stats ---
export interface RallyPlayerSpeed {
  playerId: number
  avgSpeed: number       // km/h (mean of non-zero frames only)
  maxSpeed: number       // km/h
  distanceCovered: number // meters (integrated from per-frame speed)
  sampleCount: number    // frames with valid speed > 0
  totalFrames: number    // total frames in rally for this player
}

export interface RallySpeedStats {
  rallyId: number
  players: RallyPlayerSpeed[]
  reliable: boolean      // true if >= 30% of frames had valid speed data
}

// --- Shot Placement ---
export interface ShotPlacement {
  shotType: string
  position: { x: number; y: number }  // court coordinates (normalized 0-1)
  playerId: number
  frame: number
}

export interface ShotPlacementHeatmap {
  shotType: string
  grid: number[][]  // 2D grid of counts
  total: number
}

// --- Recovery Analysis ---
export interface RecoveryEvent {
  playerId: number
  shotFrame: number
  shotTimestamp: number
  recoveryFrame: number
  recoveryTimestamp: number
  recoveryTimeSeconds: number
  shotPosition: { x: number; y: number }
  recoveryPosition: { x: number; y: number }
  basePosition: { x: number; y: number }  // ideal center position
  distanceFromBase: number  // how far from base at recovery point (pixels, relative comparison only)
  quality: 'excellent' | 'good' | 'fair' | 'poor'
}

// --- Fatigue Analysis ---
export interface FatigueSegment {
  segmentIndex: number
  startTimestamp: number
  endTimestamp: number
  playerId: number
  avgSpeed: number
  maxSpeed: number
  distanceCovered: number
  avgRecoveryTime: number
  courtCoverage: number  // percentage of court covered
}

export interface FatigueProfile {
  playerId: number
  segments: FatigueSegment[]
  speedDeclinePercent: number  // % decline from first to last segment
  recoveryDeclinePercent: number
  coverageDeclinePercent: number
  fatigueOnsetSegment: number | null  // segment where decline starts
}

// --- Reaction Time ---
export interface ReactionEvent {
  playerId: number
  opponentShotFrame: number
  firstMovementFrame: number
  reactionTimeMs: number
  opponentShotTimestamp: number
  movementStartTimestamp: number
}

// --- Movement Efficiency ---
export interface MovementEfficiency {
  playerId: number
  totalDistance: number
  usefulDistance: number  // distance toward shuttle/base
  wastedDistance: number  // lateral/backward movement not toward objective
  efficiencyScore: number  // 0-100
  avgDirectness: number   // ratio of displacement to distance per segment
}

// --- Pressure Index ---
export interface PressureEvent {
  frame: number
  timestamp: number
  playerId: number  // player who hit the shot
  pressureScore: number  // 0-100
  factors: {
    shotSpeed: number
    placementDifficulty: number  // distance from opponent's position
    recoveryTimeForced: number   // time pressure on opponent
    courtPositionAdvantage: number
  }
}

// =============================================================================
// TWO-PHASE PIPELINE TYPES
// =============================================================================

/**
 * Video processing status for the two-phase rally-first pipeline.
 *
 * New canonical values:
 *   - pending / uploaded — pre-processing states
 *   - processing_phase1 — running shuttle tracking + rally detection
 *   - phase1_complete — Phase 1 finished; rally clips available for review
 *   - processing_phase2 — running full per-frame analysis on selected rallies
 *   - completed — Phase 2 merged; full analytics available
 *   - failed_phase1 / failed_phase2 — phase-specific failure
 *
 * Legacy values ('processing', 'failed') are tolerated so historical rows
 * still type-check; new code should emit the phase-specific values.
 */
export type VideoStatus =
  | 'pending'
  | 'uploaded'
  | 'processing_phase1'
  | 'phase1_complete'
  | 'processing_phase2'
  | 'completed'
  | 'failed_phase1'
  | 'failed_phase2'
  // Legacy values tolerated for historical rows.
  | 'processing'
  | 'failed'

/**
 * Phase-1-only result shape: rally segmentation + shuttle positions.
 * No per-frame skeletons / analytics yet — those come in Phase 2.
 */
export interface Phase1Results {
  phase: 'phase1'
  // Raw wire shape from the Phase-1 results JSON (snake_case from the Python
  // backend). Use `BackendRally`, not the client-side normalized `Rally`,
  // because Phase1Results models the un-normalized payload as written.
  rallies: BackendRally[]
  shuttle_positions: Record<number, { x: number; y: number; visible: boolean }>
  fps: number
  total_frames: number
  video_metadata: {
    duration_seconds: number | null
    filename: string | null
  }
}

// TODO(two-phase-pipeline): no aggregate `Analytics` type exists in this file
// today. Discrete analytics interfaces already defined elsewhere in this file
// include: RallySpeedStats, FatigueProfile, MovementEfficiency, PressureEvent,
// and any per-rally/per-player metrics composed by `useAdvancedAnalytics.ts`.
// When the Phase-2 merge step lands, replace `any` with the real aggregate
// shape grouping these.
export type Analytics = any

/**
 * Full analysis result after Phase 2 merges into Phase 1 data.
 * Same fields as Phase1Results, plus per-frame skeletons and analytics.
 * `phase` flips from 'phase1' to 'completed' once Phase 2 is merged in.
 */
export interface FullAnalysisResult extends Omit<Phase1Results, 'phase'> {
  phase: 'phase1' | 'completed'
  skeleton_frames?: SkeletonFrame[]
  analytics?: Analytics
}

