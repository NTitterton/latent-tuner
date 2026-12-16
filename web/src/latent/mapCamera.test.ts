import { describe, expect, it } from 'vitest';
import {
  MAX_MAP_ZOOM,
  computePinchCamera,
  computeZoomTowardPoint,
  mapToScreen,
  screenToMap,
  type MapCamera,
} from './mapCamera';

describe('LatentMap camera math (pinch-zoom, pinch-drag, double-tap)', () => {
  const W = 400;
  const H = 600;

  it('pins the world coordinate under the midpoint during pinch-zoom and follows midpoint during pinch-drag', () => {
    const startCam: MapCamera = { zoom: 1.5, panX: 0.1, panY: -0.2 };
    const startMid = { sx: 280, sy: 180 };
    const anchor = screenToMap(startMid.sx, startMid.sy, W, H, startCam);

    // Spread fingers 2x AND drag midpoint by (+45, -30) simultaneously
    const nextMid = { sx: startMid.sx + 45, sy: startMid.sy - 30 };
    const nextCam = computePinchCamera({
      startZoom: startCam.zoom,
      startDist: 100,
      currDist: 200,
      anchorMx: anchor.mx,
      anchorMy: anchor.my,
      midSx: nextMid.sx,
      midSy: nextMid.sy,
      w: W,
      h: H,
    });

    expect(nextCam.zoom).toBeCloseTo(3.0, 5);
    const projected = mapToScreen(anchor.mx, anchor.my, W, H, nextCam);
    expect(projected.sx).toBeCloseTo(nextMid.sx, 4);
    expect(projected.sy).toBeCloseTo(nextMid.sy, 4);
  });

  it('zooms around cursor with centerPull=0 keeping the world point fixed', () => {
    const cam: MapCamera = { zoom: 2.0, panX: -0.15, panY: 0.25 };
    const cursor = { sx: 110, sy: 440 };
    const before = screenToMap(cursor.sx, cursor.sy, W, H, cam);

    const next = computeZoomTowardPoint({
      cam,
      sx: cursor.sx,
      sy: cursor.sy,
      w: W,
      h: H,
      factor: 1.5,
      centerPull: 0,
    });

    expect(next.zoom).toBeCloseTo(3.0, 5);
    const afterScreen = mapToScreen(before.mx, before.my, W, H, next);
    expect(afterScreen.sx).toBeCloseTo(cursor.sx, 4);
    expect(afterScreen.sy).toBeCloseTo(cursor.sy, 4);
  });

  it('double-tap zooms in and pulls tapped spot toward screen center', () => {
    const cam: MapCamera = { zoom: 1.0, panX: 0, panY: 0 };
    const tap = { sx: 340, sy: 120 }; // upper-right corner
    const tappedWorld = screenToMap(tap.sx, tap.sy, W, H, cam);

    const next = computeZoomTowardPoint({
      cam,
      sx: tap.sx,
      sy: tap.sy,
      w: W,
      h: H,
      factor: 2.2,
      centerPull: 0.65,
    });

    expect(next.zoom).toBeCloseTo(2.2, 5);
    const afterScreen = mapToScreen(tappedWorld.mx, tappedWorld.my, W, H, next);
    // Distance to center should shrink to 35% of original offset
    const beforeDist = Math.hypot(tap.sx - W * 0.5, tap.sy - H * 0.5);
    const afterDist = Math.hypot(afterScreen.sx - W * 0.5, afterScreen.sy - H * 0.5);
    expect(afterDist).toBeCloseTo(beforeDist * 0.35, 3);
  });

  it('clamps zoom to MAX_MAP_ZOOM', () => {
    const cam: MapCamera = { zoom: 20, panX: 0, panY: 0 };
    const next = computeZoomTowardPoint({
      cam,
      sx: 200,
      sy: 300,
      w: W,
      h: H,
      factor: 2.2,
      centerPull: 0.65,
    });
    expect(next.zoom).toBe(MAX_MAP_ZOOM);
  });
});
