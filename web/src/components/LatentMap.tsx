import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Crosshair, LocateFixed, RotateCcw, ZoomIn, ZoomOut } from 'lucide-react';
import type { ClusterInfo, RankedSong, Song, TrailPoint } from '../types';
import {
  MAX_MAP_ZOOM,
  MIN_MAP_ZOOM,
  baseMapScale,
  clampZoom,
  computePinchCamera,
  computeZoomTowardPoint,
  mapToScreen,
  screenToMap,
  type MapCamera,
} from '../latent/mapCamera';

interface LatentMapProps {
  songs: Song[];
  clusters: ClusterInfo[];
  homePos: { x: number; y: number };
  activePos: { x: number; y: number };
  trail: TrailPoint[];
  topRecs: RankedSong[];
  likedVideoIds: Set<string>;
  currentVideoId: string | null;
  onTeleportMapPoint: (x: number, y: number) => void;
  onSelectSong: (song: Song, play: boolean) => void;
  onTeleportCluster: (cluster: ClusterInfo) => void;
}

const DOUBLE_TAP_MS = 290;
const DOUBLE_TAP_DIST_PX = 38;
const DOUBLE_TAP_ZOOM_FACTOR = 2.2;

export const LatentMap: React.FC<LatentMapProps> = ({
  songs,
  clusters,
  homePos,
  activePos,
  trail,
  topRecs,
  likedVideoIds,
  currentVideoId,
  onTeleportMapPoint,
  onSelectSong,
  onTeleportCluster,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [camera, setCamera] = useState<MapCamera>({ zoom: 1.0, panX: 0, panY: 0 });
  const cameraRef = useRef<MapCamera>(camera);
  const [viewSize, setViewSize] = useState({ w: 0, h: 0 });
  const [showLabels, setShowLabels] = useState(true);
  const [hovered, setHovered] = useState<{ song: Song; sx: number; sy: number } | null>(null);

  const dragRef = useRef<{
    down: boolean;
    moved: boolean;
    hadMultiTouch: boolean;
    startX: number;
    startY: number;
    panX: number;
    panY: number;
  }>({
    down: false,
    moved: false,
    hadMultiTouch: false,
    startX: 0,
    startY: 0,
    panX: 0,
    panY: 0,
  });

  const pointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const touchPinchActiveRef = useRef(false);
  const pinchRef = useRef<{
    startDist: number;
    startZoom: number;
    anchorMx: number;
    anchorMy: number;
  } | null>(null);

  const lastTapRef = useRef<{ time: number; sx: number; sy: number } | null>(null);
  const tapTimerRef = useRef<number | null>(null);
  const animRafRef = useRef<number | null>(null);

  const cancelAnimation = useCallback(() => {
    if (animRafRef.current !== null) {
      window.cancelAnimationFrame(animRafRef.current);
      animRafRef.current = null;
    }
  }, []);

  const updateCamera = useCallback((next: MapCamera) => {
    cameraRef.current = next;
    setCamera(next);
  }, []);

  const animateCameraTo = useCallback(
    (target: MapCamera, durationMs = 220) => {
      cancelAnimation();
      const from = { ...cameraRef.current };
      const t0 = performance.now();
      const step = (now: number) => {
        const raw = Math.min(1, (now - t0) / durationMs);
        const ease = 1 - (1 - raw) ** 3; // cubic ease-out
        const next: MapCamera = {
          zoom: from.zoom + (target.zoom - from.zoom) * ease,
          panX: from.panX + (target.panX - from.panX) * ease,
          panY: from.panY + (target.panY - from.panY) * ease,
        };
        updateCamera(next);
        if (raw < 1) {
          animRafRef.current = window.requestAnimationFrame(step);
        } else {
          animRafRef.current = null;
        }
      };
      animRafRef.current = window.requestAnimationFrame(step);
    },
    [cancelAnimation, updateCamera],
  );

  useEffect(() => {
    return () => {
      cancelAnimation();
      if (tapTimerRef.current !== null) {
        window.clearTimeout(tapTimerRef.current);
      }
    };
  }, [cancelAnimation]);

  // Track container resizes cleanly so canvas never stretches or goes blank
  useEffect(() => {
    const wrap = wrapRef.current;
    if (!wrap) return;
    const update = () => {
      setViewSize({ w: wrap.clientWidth, h: wrap.clientHeight });
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(wrap);
    return () => ro.disconnect();
  }, []);

  // Native non-passive listeners so iOS Safari never hijacks pinch-zoom / page-scroll
  // and desktop wheel/trackpad pinch zooms smoothly toward the cursor.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      cancelAnimation();
      const rect = canvas.getBoundingClientRect();
      if (rect.width < 10 || rect.height < 10) return;
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      // Trackpad pinch sets ctrlKey=true with smaller continuous deltaY values
      const sensitivity = e.ctrlKey ? 0.01 : 0.0022;
      const factor = Math.exp(-Math.max(-180, Math.min(180, e.deltaY)) * sensitivity);
      const next = computeZoomTowardPoint({
        cam: cameraRef.current,
        sx,
        sy,
        w: rect.width,
        h: rect.height,
        factor,
        centerPull: 0,
      });
      updateCamera(next);
    };

    const startTouchPinch = (t1: Touch, t2: Touch) => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width < 10 || rect.height < 10) return;
      if (tapTimerRef.current !== null) {
        window.clearTimeout(tapTimerRef.current);
        tapTimerRef.current = null;
      }
      lastTapRef.current = null;
      cancelAnimation();
      const midSx = (t1.clientX + t2.clientX) * 0.5 - rect.left;
      const midSy = (t1.clientY + t2.clientY) * 0.5 - rect.top;
      const cam = cameraRef.current;
      const anchor = screenToMap(midSx, midSy, rect.width, rect.height, cam);
      pinchRef.current = {
        startDist: Math.hypot(t1.clientX - t2.clientX, t1.clientY - t2.clientY),
        startZoom: cam.zoom,
        anchorMx: anchor.mx,
        anchorMy: anchor.my,
      };
      touchPinchActiveRef.current = true;
      dragRef.current.down = false;
      dragRef.current.moved = true;
      dragRef.current.hadMultiTouch = true;
      setHovered(null);
    };

    const onTouchStart = (e: TouchEvent) => {
      if (e.touches.length >= 2) {
        e.preventDefault();
        startTouchPinch(e.touches[0], e.touches[1]);
      }
    };

    const onTouchMove = (e: TouchEvent) => {
      // Prevent iOS Safari page scroll / rubber-band / native page zoom on the canvas
      e.preventDefault();
      if (e.touches.length >= 2) {
        const t1 = e.touches[0];
        const t2 = e.touches[1];
        if (!pinchRef.current) {
          startTouchPinch(t1, t2);
        }
        const pinch = pinchRef.current;
        const rect = canvas.getBoundingClientRect();
        if (pinch && rect.width > 10 && rect.height > 10) {
          const currDist = Math.hypot(t1.clientX - t2.clientX, t1.clientY - t2.clientY);
          const midSx = (t1.clientX + t2.clientX) * 0.5 - rect.left;
          const midSy = (t1.clientY + t2.clientY) * 0.5 - rect.top;
          const nextCam = computePinchCamera({
            startZoom: pinch.startZoom,
            startDist: pinch.startDist,
            currDist,
            anchorMx: pinch.anchorMx,
            anchorMy: pinch.anchorMy,
            midSx,
            midSy,
            w: rect.width,
            h: rect.height,
          });
          updateCamera(nextCam);
        }
        return;
      }

      // Continue 1-finger pan smoothly after lifting either finger from a 2-finger pinch
      if (e.touches.length === 1 && dragRef.current.down && dragRef.current.hadMultiTouch) {
        const t = e.touches[0];
        const rect = canvas.getBoundingClientRect();
        const cam = cameraRef.current;
        const scale = baseMapScale(rect.width, rect.height) * cam.zoom;
        if (scale > 0) {
          updateCamera({
            zoom: cam.zoom,
            panX: dragRef.current.panX + (t.clientX - dragRef.current.startX) / scale,
            panY: dragRef.current.panY - (t.clientY - dragRef.current.startY) / scale,
          });
        }
      }
    };

    const onTouchEnd = (e: TouchEvent) => {
      if (e.touches.length >= 2) {
        startTouchPinch(e.touches[0], e.touches[1]);
        return;
      }
      if (touchPinchActiveRef.current && e.touches.length === 1) {
        // Seamless transition from 2-finger pinch-drag -> 1-finger pan without jump or tap
        touchPinchActiveRef.current = false;
        pinchRef.current = null;
        const t = e.touches[0];
        const cam = cameraRef.current;
        dragRef.current = {
          down: true,
          moved: true,
          hadMultiTouch: true,
          startX: t.clientX,
          startY: t.clientY,
          panX: cam.panX,
          panY: cam.panY,
        };
        return;
      }
      if (e.touches.length === 0) {
        touchPinchActiveRef.current = false;
        pinchRef.current = null;
        pointersRef.current.clear();
        if (dragRef.current.hadMultiTouch) {
          dragRef.current.down = false;
        }
      }
    };

    const onSafariGesture = (e: Event) => {
      e.preventDefault();
    };

    canvas.addEventListener('wheel', onWheel, { passive: false });
    canvas.addEventListener('touchstart', onTouchStart, { passive: false });
    canvas.addEventListener('touchmove', onTouchMove, { passive: false });
    canvas.addEventListener('touchend', onTouchEnd, { passive: true });
    canvas.addEventListener('touchcancel', onTouchEnd, { passive: true });
    canvas.addEventListener('gesturestart', onSafariGesture, { passive: false });
    canvas.addEventListener('gesturechange', onSafariGesture, { passive: false });
    canvas.addEventListener('gestureend', onSafariGesture, { passive: false });
    return () => {
      canvas.removeEventListener('wheel', onWheel);
      canvas.removeEventListener('touchstart', onTouchStart);
      canvas.removeEventListener('touchmove', onTouchMove);
      canvas.removeEventListener('touchend', onTouchEnd);
      canvas.removeEventListener('touchcancel', onTouchEnd);
      canvas.removeEventListener('gesturestart', onSafariGesture);
      canvas.removeEventListener('gesturechange', onSafariGesture);
      canvas.removeEventListener('gestureend', onSafariGesture);
    };
  }, [cancelAnimation, updateCamera]);

  const clusterColor = (cid: number) => clusters[cid]?.color ?? '#38bdf8';

  const toScreen = (mx: number, my: number, w: number, h: number) =>
    mapToScreen(mx, my, w, h, camera);

  const centerOnActive = () => {
    animateCameraTo({
      zoom: Math.max(cameraRef.current.zoom, 2.2),
      panX: -activePos.x,
      panY: -activePos.y,
    });
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;

    const dpr = window.devicePixelRatio || 1;
    const w = wrap.clientWidth;
    const h = wrap.clientHeight;
    if (w < 10 || h < 10) return;

    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const { zoom } = camera;

    // Subtle radar grid
    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.08)';
    ctx.lineWidth = 1;
    const center = mapToScreen(0, 0, w, h, camera);
    const unitR = baseMapScale(w, h) * zoom;
    for (const rFrac of [0.33, 0.66, 1.0]) {
      ctx.beginPath();
      ctx.arc(center.sx, center.sy, unitR * rFrac, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.moveTo(0, center.sy);
    ctx.lineTo(w, center.sy);
    ctx.moveTo(center.sx, 0);
    ctx.lineTo(center.sx, h);
    ctx.stroke();

    const nearbyRecs = topRecs.slice(0, 18);
    const topRecIds = new Set(nearbyRecs.map((r) => r.song.id));

    // Pass 1: Background catalog stars (subtly dimmed so nearby + liked + user pop!)
    for (let i = 0; i < songs.length; i++) {
      const s = songs[i];
      if (topRecIds.has(s.id) || s.videoId === currentVideoId) continue;
      const { sx, sy } = mapToScreen(s.x, s.y, w, h, camera);
      if (sx < -6 || sx > w + 6 || sy < -6 || sy > h + 6) continue;

      const isLiked = s.isLiked || likedVideoIds.has(s.videoId);
      ctx.fillStyle = clusterColor(s.cluster);
      ctx.globalAlpha = isLiked ? 0.85 : zoom > 6 ? 0.55 : 0.3;
      const zoomBoost = zoom > 5 ? Math.min(1.6, (zoom - 5) * 0.12) : 0;
      const r = (isLiked ? 2.6 : 1.6) + zoomBoost;
      ctx.beginPath();
      ctx.arc(sx, sy, r, 0, Math.PI * 2);
      ctx.fill();

      if (isLiked) {
        ctx.globalAlpha = 0.75;
        ctx.strokeStyle = '#fbbf24';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(sx, sy, r + 1.8, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;

    // Pass 2: Movement breadcrumb trail
    if (trail.length > 1) {
      ctx.strokeStyle = 'rgba(167, 139, 250, 0.8)';
      ctx.lineWidth = 1.8;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      trail.forEach((pt, idx) => {
        const sc = mapToScreen(pt.x, pt.y, w, h, camera);
        if (idx === 0) ctx.moveTo(sc.sx, sc.sy);
        else ctx.lineTo(sc.sx, sc.sy);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Pass 3: Glowing spokes & dots for the top 18 nearby recommended songs!
    const activeSc = mapToScreen(activePos.x, activePos.y, w, h, camera);
    for (let idx = 0; idx < nearbyRecs.length; idx++) {
      const s = nearbyRecs[idx].song;
      const sp = mapToScreen(s.x, s.y, w, h, camera);

      // Spoke line from YOU to nearby song
      ctx.strokeStyle = idx < 6 ? 'rgba(56, 189, 248, 0.45)' : 'rgba(56, 189, 248, 0.2)';
      ctx.lineWidth = idx < 6 ? 1.3 : 0.9;
      ctx.beginPath();
      ctx.moveTo(activeSc.sx, activeSc.sy);
      ctx.lineTo(sp.sx, sp.sy);
      ctx.stroke();

      // Halo + bright dot
      const dotR = idx < 6 ? 5 : 4;
      ctx.fillStyle = 'rgba(56, 189, 248, 0.22)';
      ctx.beginPath();
      ctx.arc(sp.sx, sp.sy, dotR + 4, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = clusterColor(s.cluster);
      ctx.beginPath();
      ctx.arc(sp.sx, sp.sy, dotR, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = '#e0f2fe';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(sp.sx, sp.sy, dotR, 0, Math.PI * 2);
      ctx.stroke();

      // Crisp label for top 6 closest recommendations
      if (showLabels && idx < 6) {
        const shortTitle = s.title.length > 20 ? `${s.title.slice(0, 19)}…` : s.title;
        ctx.font = '600 10.5px -apple-system, BlinkMacSystemFont, sans-serif';
        const tw = ctx.measureText(shortTitle).width;
        const lx = sp.sx + 9;
        const ly = sp.sy + 3;
        ctx.fillStyle = 'rgba(8, 12, 20, 0.78)';
        ctx.fillRect(lx - 3, ly - 10, tw + 6, 14);
        ctx.fillStyle = '#e6edf7';
        ctx.fillText(shortTitle, lx, ly);
      }
    }

    // Highlight currently playing song if set
    if (currentVideoId) {
      const playing = songs.find((s) => s.videoId === currentVideoId);
      if (playing) {
        const sp = mapToScreen(playing.x, playing.y, w, h, camera);
        ctx.strokeStyle = '#34d399';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(sp.sx, sp.sy, 9, 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillStyle = '#34d399';
        ctx.beginPath();
        ctx.arc(sp.sx, sp.sy, 4.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Home vector beacon
    const homeSc = mapToScreen(homePos.x, homePos.y, w, h, camera);
    ctx.fillStyle = 'rgba(244, 114, 182, 0.2)';
    ctx.beginPath();
    ctx.arc(homeSc.sx, homeSc.sy, 13, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#f472b6';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(homeSc.sx, homeSc.sy, 8, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = '#f472b6';
    ctx.beginPath();
    ctx.arc(homeSc.sx, homeSc.sy, 3.8, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = '700 10px ui-monospace, monospace';
    ctx.fillStyle = '#f9a8d4';
    ctx.fillText('HOME', homeSc.sx + 11, homeSc.sy + 3);

    // Active tuned user vector crosshair (YOU)
    ctx.fillStyle = 'rgba(56, 189, 248, 0.18)';
    ctx.beginPath();
    ctx.arc(activeSc.sx, activeSc.sy, 18, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.arc(activeSc.sx, activeSc.sy, 11, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(activeSc.sx - 17, activeSc.sy);
    ctx.lineTo(activeSc.sx - 6, activeSc.sy);
    ctx.moveTo(activeSc.sx + 6, activeSc.sy);
    ctx.lineTo(activeSc.sx + 17, activeSc.sy);
    ctx.moveTo(activeSc.sx, activeSc.sy - 17);
    ctx.lineTo(activeSc.sx, activeSc.sy - 6);
    ctx.moveTo(activeSc.sx, activeSc.sy + 6);
    ctx.lineTo(activeSc.sx, activeSc.sy + 17);
    ctx.stroke();
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(activeSc.sx, activeSc.sy, 4.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = '700 11px ui-monospace, monospace';
    ctx.fillStyle = '#38bdf8';
    ctx.fillText('YOU', activeSc.sx + 15, activeSc.sy - 9);
  }, [songs, clusters, homePos, activePos, trail, topRecs, likedVideoIds, currentVideoId, camera, viewSize, showLabels]);

  const findNearestSong = (sx: number, sy: number): Song | null => {
    const wrap = wrapRef.current;
    if (!wrap) return null;
    const w = wrap.clientWidth;
    const h = wrap.clientHeight;
    let best: Song | null = null;
    let bestD2 = 169; // 13px radius
    // Prioritize hovering top nearby recommendations first
    const top18 = topRecs.slice(0, 18).map((r) => r.song);
    for (const s of top18) {
      const sc = toScreen(s.x, s.y, w, h);
      const dx = sc.sx - sx;
      const dy = sc.sy - sy;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) {
        bestD2 = d2;
        best = s;
      }
    }
    if (best) return best;
    for (let i = 0; i < songs.length; i++) {
      const s = songs[i];
      const sc = toScreen(s.x, s.y, w, h);
      const dx = sc.sx - sx;
      const dy = sc.sy - sy;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) {
        bestD2 = d2;
        best = s;
      }
    }
    return best;
  };

  const beginPinchAnchor = (rect: DOMRect) => {
    const pts = [...pointersRef.current.values()];
    if (pts.length < 2) return;
    const [p1, p2] = pts;
    const midSx = (p1.x + p2.x) * 0.5 - rect.left;
    const midSy = (p1.y + p2.y) * 0.5 - rect.top;
    const cam = cameraRef.current;
    const anchor = screenToMap(midSx, midSy, rect.width, rect.height, cam);
    pinchRef.current = {
      startDist: Math.hypot(p1.x - p2.x, p1.y - p2.y),
      startZoom: cam.zoom,
      anchorMx: anchor.mx,
      anchorMy: anchor.my,
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    cancelAnimation();
    if (e.pointerType === 'mouse') {
      e.currentTarget.setPointerCapture?.(e.pointerId);
    }
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (touchPinchActiveRef.current || pointersRef.current.size >= 2) {
      if (tapTimerRef.current !== null) {
        window.clearTimeout(tapTimerRef.current);
        tapTimerRef.current = null;
      }
      lastTapRef.current = null;
      if (!touchPinchActiveRef.current) {
        beginPinchAnchor(e.currentTarget.getBoundingClientRect());
      }
      dragRef.current.down = false;
      dragRef.current.moved = true;
      dragRef.current.hadMultiTouch = true;
      setHovered(null);
      return;
    }

    const cam = cameraRef.current;
    dragRef.current = {
      down: true,
      moved: false,
      hadMultiTouch: false,
      startX: e.clientX,
      startY: e.clientY,
      panX: cam.panX,
      panY: cam.panY,
    };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;

    if (pointersRef.current.has(e.pointerId)) {
      pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    }

    if (touchPinchActiveRef.current || (e.pointerType === 'touch' && dragRef.current.hadMultiTouch)) {
      return;
    }

    // Fallback simultaneous 2-pointer pinch-zoom + pinch-drag (non-touch multi-pointer devices)
    if (pointersRef.current.size >= 2) {
      if (!pinchRef.current) {
        beginPinchAnchor(rect);
      }
      const pinch = pinchRef.current;
      if (pinch && rect.width > 10 && rect.height > 10) {
        const [p1, p2] = [...pointersRef.current.values()];
        const currDist = Math.hypot(p1.x - p2.x, p1.y - p2.y);
        const midSx = (p1.x + p2.x) * 0.5 - rect.left;
        const midSy = (p1.y + p2.y) * 0.5 - rect.top;
        const nextCam = computePinchCamera({
          startZoom: pinch.startZoom,
          startDist: pinch.startDist,
          currDist,
          anchorMx: pinch.anchorMx,
          anchorMy: pinch.anchorMy,
          midSx,
          midSy,
          w: rect.width,
          h: rect.height,
        });
        updateCamera(nextCam);
      }
      return;
    }

    if (dragRef.current.down) {
      const dx = e.clientX - dragRef.current.startX;
      const dy = e.clientY - dragRef.current.startY;
      if (dragRef.current.moved || Math.hypot(dx, dy) > 5) {
        dragRef.current.moved = true;
        const cam = cameraRef.current;
        const scale = baseMapScale(rect.width, rect.height) * cam.zoom;
        if (scale > 0) {
          updateCamera({
            zoom: cam.zoom,
            panX: dragRef.current.panX + dx / scale,
            panY: dragRef.current.panY - dy / scale,
          });
        }
      }
      return;
    }

    if (e.pointerType === 'mouse') {
      const hit = findNearestSong(sx, sy);
      setHovered(hit ? { song: hit, sx, sy } : null);
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    pointersRef.current.delete(e.pointerId);

    // Transition smoothly from 2 fingers -> 1 finger pan without jump or stray tap
    if (pointersRef.current.size === 1) {
      pinchRef.current = null;
      const [remaining] = [...pointersRef.current.values()];
      const cam = cameraRef.current;
      dragRef.current = {
        down: true,
        moved: true,
        hadMultiTouch: true,
        startX: remaining.x,
        startY: remaining.y,
        panX: cam.panX,
        panY: cam.panY,
      };
      return;
    }

    if (pointersRef.current.size >= 2) {
      beginPinchAnchor(e.currentTarget.getBoundingClientRect());
      return;
    }

    pinchRef.current = null;
    const wasDrag = dragRef.current.moved;
    const hadMultiTouch = dragRef.current.hadMultiTouch;
    dragRef.current.down = false;
    dragRef.current.hadMultiTouch = false;
    if (wasDrag || hadMultiTouch) return;

    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const now = performance.now();

    // Check for double-tap / double-click: zoom 2.2x smoothly in the tapped spot's direction
    const prev = lastTapRef.current;
    if (
      !e.shiftKey &&
      prev &&
      now - prev.time <= DOUBLE_TAP_MS &&
      Math.hypot(sx - prev.sx, sy - prev.sy) <= DOUBLE_TAP_DIST_PX
    ) {
      if (tapTimerRef.current !== null) {
        window.clearTimeout(tapTimerRef.current);
        tapTimerRef.current = null;
      }
      lastTapRef.current = null;
      const target = computeZoomTowardPoint({
        cam: cameraRef.current,
        sx,
        sy,
        w: rect.width,
        h: rect.height,
        factor: DOUBLE_TAP_ZOOM_FACTOR,
        centerPull: 0.65,
      });
      animateCameraTo(target, 220);
      return;
    }

    // Immediate Shift+click play on desktop
    if (e.shiftKey) {
      const hit = findNearestSong(sx, sy);
      if (hit) onSelectSong(hit, true);
      return;
    }

    // Disambiguate single-tap teleport vs second tap of a double-tap
    lastTapRef.current = { time: now, sx, sy };
    const snapCam = { ...cameraRef.current };
    const snapW = rect.width;
    const snapH = rect.height;
    if (tapTimerRef.current !== null) {
      window.clearTimeout(tapTimerRef.current);
    }
    tapTimerRef.current = window.setTimeout(() => {
      tapTimerRef.current = null;
      const hit = findNearestSong(sx, sy);
      if (hit) {
        onSelectSong(hit, false);
        return;
      }
      const { mx, my } = screenToMap(sx, sy, snapW, snapH, snapCam);
      onTeleportMapPoint(mx, my);
    }, DOUBLE_TAP_MS - 30);
  };

  const handlePointerCancel = (e: React.PointerEvent<HTMLCanvasElement>) => {
    pointersRef.current.delete(e.pointerId);
    if (pointersRef.current.size < 2) pinchRef.current = null;
    if (pointersRef.current.size === 0) {
      dragRef.current.down = false;
      dragRef.current.hadMultiTouch = false;
    }
  };

  const zoomByCenter = (factor: number) => {
    const cam = cameraRef.current;
    animateCameraTo({ ...cam, zoom: clampZoom(cam.zoom * factor) }, 160);
  };

  return (
    <div className="pane">
      <div className="pane-header">
        <div className="pane-title">
          <LocateFixed size={14} color="#38bdf8" />
          256-D Latent Constellation
        </div>
        <div style={{ display: 'flex', gap: 4, alignItems: 'center' }}>
          <button
            className="btn sm"
            title="Zoom in and center on your current position"
            onClick={centerOnActive}
          >
            <Crosshair size={12} /> Focus Me
          </button>
          <button
            className="btn sm"
            title="Toggle nearby song labels"
            onClick={() => setShowLabels((v) => !v)}
          >
            {showLabels ? 'Labels On' : 'Labels Off'}
          </button>
          <button
            className="icon-btn"
            title="Zoom in"
            disabled={camera.zoom >= MAX_MAP_ZOOM}
            onClick={() => zoomByCenter(1.35)}
          >
            <ZoomIn size={14} />
          </button>
          <button
            className="icon-btn"
            title="Zoom out"
            disabled={camera.zoom <= MIN_MAP_ZOOM}
            onClick={() => zoomByCenter(1 / 1.35)}
          >
            <ZoomOut size={14} />
          </button>
          <button
            className="icon-btn"
            title="Reset view"
            onClick={() => animateCameraTo({ zoom: 1, panX: 0, panY: 0 }, 200)}
          >
            <RotateCcw size={14} />
          </button>
        </div>
      </div>

      <div className="map-wrapper" ref={wrapRef}>
        <canvas
          ref={canvasRef}
          className="map-canvas"
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerCancel}
          onPointerLeave={(e) => {
            if (e.pointerType === 'mouse') {
              dragRef.current.down = false;
              setHovered(null);
            }
          }}
        />

        <div className="map-overlay-top">
          <div className="map-chip hide-mobile">
            Click to teleport · Double-click to zoom · Shift+click star to play · Drag to pan · Scroll to zoom
          </div>
          <div className="map-chip">
            <span style={{ color: '#e0f2fe' }}>◉</span> Nearby 18
            <span style={{ color: '#fbbf24' }}>●</span> Liked
            <span style={{ color: '#f472b6' }}>◉</span> Home
            <span style={{ color: '#38bdf8' }}>⊕</span> You
          </div>
        </div>

        {hovered && (
          <div
            className="map-tooltip"
            style={{
              left: Math.min(hovered.sx + 14, Math.max(10, (wrapRef.current?.clientWidth ?? 400) - 245)),
              top: Math.max(10, hovered.sy - 62),
            }}
          >
            <div style={{ fontWeight: 700, marginBottom: 2 }}>{hovered.song.title}</div>
            <div style={{ color: '#8b9bb8', fontSize: 11 }}>{hovered.song.artist}</div>
            {hovered.song.tags.length > 0 && (
              <div style={{ marginTop: 4, display: 'flex', gap: 4, flexWrap: 'wrap' }}>
                {hovered.song.tags.slice(0, 3).map((t) => (
                  <span key={t} className="mini-tag">{t}</span>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      <div className="map-legend">
        {clusters.map((c) => (
          <button
            key={c.id}
            className="legend-item"
            title={`Teleport to ${c.name} (${c.count} songs)`}
            onClick={() => onTeleportCluster(c)}
          >
            <span className="legend-dot" style={{ background: c.color }} />
            <span>{c.name}</span>
          </button>
        ))}
      </div>
    </div>
  );
};
