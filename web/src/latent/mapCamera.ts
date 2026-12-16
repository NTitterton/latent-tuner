export interface MapCamera {
  zoom: number;
  panX: number;
  panY: number;
}

export const MIN_MAP_ZOOM = 0.65;
export const MAX_MAP_ZOOM = 25;

export function clampZoom(z: number): number {
  return Math.max(MIN_MAP_ZOOM, Math.min(MAX_MAP_ZOOM, z));
}

export function baseMapScale(w: number, h: number): number {
  return Math.min(w, h) * 0.43;
}

export function mapToScreen(
  mx: number,
  my: number,
  w: number,
  h: number,
  cam: MapCamera,
): { sx: number; sy: number } {
  const scale = baseMapScale(w, h) * cam.zoom;
  return {
    sx: w * 0.5 + (mx + cam.panX) * scale,
    sy: h * 0.5 - (my + cam.panY) * scale,
  };
}

export function screenToMap(
  sx: number,
  sy: number,
  w: number,
  h: number,
  cam: MapCamera,
): { mx: number; my: number } {
  const scale = baseMapScale(w, h) * cam.zoom;
  if (scale <= 0) return { mx: 0, my: 0 };
  return {
    mx: (sx - w * 0.5) / scale - cam.panX,
    my: -(sy - h * 0.5) / scale - cam.panY,
  };
}

/**
 * Compute new camera during simultaneous two-finger pinch-zoom + pinch-drag.
 * Keeps the world point (anchorMx, anchorMy) that started under the initial
 * two-finger midpoint pinned directly under the live midpoint (midSx, midSy).
 */
export function computePinchCamera(params: {
  startZoom: number;
  startDist: number;
  currDist: number;
  anchorMx: number;
  anchorMy: number;
  midSx: number;
  midSy: number;
  w: number;
  h: number;
}): MapCamera {
  const { startZoom, startDist, currDist, anchorMx, anchorMy, midSx, midSy, w, h } = params;
  const ratio = startDist > 8 ? currDist / startDist : 1;
  const nextZoom = clampZoom(startZoom * ratio);
  const scale = baseMapScale(w, h) * nextZoom;
  if (scale <= 0) {
    return { zoom: nextZoom, panX: 0, panY: 0 };
  }
  return {
    zoom: nextZoom,
    panX: (midSx - w * 0.5) / scale - anchorMx,
    panY: -(midSy - h * 0.5) / scale - anchorMy,
  };
}

/**
 * Zoom around a specific screen point (sx, sy).
 * `centerPull` in [0, 1]:
 *   - 0 keeps the exact world point under (sx, sy) pinned in place (great for mouse wheel).
 *   - 0.65 pulls the tapped world point 65% closer to screen center while zooming in
 *     (great for double-tap zoom toward a spot on mobile).
 */
export function computeZoomTowardPoint(params: {
  cam: MapCamera;
  sx: number;
  sy: number;
  w: number;
  h: number;
  factor: number;
  centerPull?: number;
}): MapCamera {
  const { cam, sx, sy, w, h, factor, centerPull = 0 } = params;
  const { mx, my } = screenToMap(sx, sy, w, h, cam);
  const nextZoom = clampZoom(cam.zoom * factor);
  const scale = baseMapScale(w, h) * nextZoom;
  if (scale <= 0) {
    return { zoom: nextZoom, panX: cam.panX, panY: cam.panY };
  }
  const keepOffset = 1 - Math.max(0, Math.min(1, centerPull));
  const targetSx = w * 0.5 + (sx - w * 0.5) * keepOffset;
  const targetSy = h * 0.5 + (sy - h * 0.5) * keepOffset;
  return {
    zoom: nextZoom,
    panX: (targetSx - w * 0.5) / scale - mx,
    panY: -(targetSy - h * 0.5) / scale - my,
  };
}
