import React, { useEffect, useRef, useState } from 'react';
import { Crosshair, LocateFixed, RotateCcw, ZoomIn, ZoomOut } from 'lucide-react';
import type { ClusterInfo, RankedSong, Song, TrailPoint } from '../types';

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
  const [zoom, setZoom] = useState(1.0);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [viewSize, setViewSize] = useState({ w: 0, h: 0 });
  const [showLabels, setShowLabels] = useState(true);
  const [hovered, setHovered] = useState<{ song: Song; sx: number; sy: number } | null>(null);
  const dragRef = useRef<{ down: boolean; moved: boolean; startX: number; startY: number; panX: number; panY: number }>({
    down: false,
    moved: false,
    startX: 0,
    startY: 0,
    panX: 0,
    panY: 0,
  });
  const pointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const pinchRef = useRef<{ dist: number; zoom: number } | null>(null);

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

  const clusterColor = (cid: number) => clusters[cid]?.color ?? '#38bdf8';

  const toScreen = (mx: number, my: number, w: number, h: number) => {
    const scale = Math.min(w, h) * 0.43 * zoom;
    return {
      sx: w * 0.5 + (mx + pan.x) * scale,
      sy: h * 0.5 - (my + pan.y) * scale,
    };
  };

  const toMap = (sx: number, sy: number, w: number, h: number) => {
    const scale = Math.min(w, h) * 0.43 * zoom;
    return {
      mx: (sx - w * 0.5) / scale - pan.x,
      my: -(sy - h * 0.5) / scale - pan.y,
    };
  };

  const centerOnActive = () => {
    setZoom((z) => Math.max(z, 2.2));
    setPan({ x: -activePos.x, y: -activePos.y });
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

    // Subtle radar grid
    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.08)';
    ctx.lineWidth = 1;
    const center = toScreen(0, 0, w, h);
    const unitR = Math.min(w, h) * 0.43 * zoom;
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
      const { sx, sy } = toScreen(s.x, s.y, w, h);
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
        const sc = toScreen(pt.x, pt.y, w, h);
        if (idx === 0) ctx.moveTo(sc.sx, sc.sy);
        else ctx.lineTo(sc.sx, sc.sy);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Pass 3: Glowing spokes & dots for the top 18 nearby recommended songs!
    const activeSc = toScreen(activePos.x, activePos.y, w, h);
    for (let idx = 0; idx < nearbyRecs.length; idx++) {
      const s = nearbyRecs[idx].song;
      const sp = toScreen(s.x, s.y, w, h);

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
        const sp = toScreen(playing.x, playing.y, w, h);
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
    const homeSc = toScreen(homePos.x, homePos.y, w, h);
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
  }, [songs, clusters, homePos, activePos, trail, topRecs, likedVideoIds, currentVideoId, zoom, pan, viewSize, showLabels]);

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

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.currentTarget.setPointerCapture?.(e.pointerId);
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pointersRef.current.size === 2) {
      const [p1, p2] = [...pointersRef.current.values()];
      pinchRef.current = {
        dist: Math.hypot(p1.x - p2.x, p1.y - p2.y),
        zoom,
      };
      dragRef.current.down = false;
      dragRef.current.moved = true;
      return;
    }
    dragRef.current = {
      down: true,
      moved: false,
      startX: e.clientX,
      startY: e.clientY,
      panX: pan.x,
      panY: pan.y,
    };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;

    if (pointersRef.current.has(e.pointerId)) {
      pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    }

    if (pointersRef.current.size === 2 && pinchRef.current) {
      const [p1, p2] = [...pointersRef.current.values()];
      const dist = Math.hypot(p1.x - p2.x, p1.y - p2.y);
      if (pinchRef.current.dist > 10) {
        const nextZoom = pinchRef.current.zoom * (dist / pinchRef.current.dist);
        setZoom(Math.max(0.65, Math.min(25, nextZoom)));
      }
      return;
    }

    if (dragRef.current.down) {
      const dx = e.clientX - dragRef.current.startX;
      const dy = e.clientY - dragRef.current.startY;
      if (Math.abs(dx) + Math.abs(dy) > 5) {
        dragRef.current.moved = true;
        const scale = Math.min(rect.width, rect.height) * 0.43 * zoom;
        setPan({
          x: dragRef.current.panX + dx / scale,
          y: dragRef.current.panY - dy / scale,
        });
      }
      return;
    }

    const hit = findNearestSong(sx, sy);
    setHovered(hit ? { song: hit, sx, sy } : null);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    pointersRef.current.delete(e.pointerId);
    if (pointersRef.current.size < 2) {
      pinchRef.current = null;
    }
    const wasDrag = dragRef.current.moved;
    dragRef.current.down = false;
    if (wasDrag || pointersRef.current.size > 0) return;

    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const hit = findNearestSong(sx, sy);
    if (hit) {
      onSelectSong(hit, e.shiftKey);
      return;
    }
    const { mx, my } = toMap(sx, sy, rect.width, rect.height);
    onTeleportMapPoint(mx, my);
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.15 : 0.87;
    setZoom((z) => Math.max(0.65, Math.min(25, z * factor)));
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
          <button className="icon-btn" title="Zoom in" onClick={() => setZoom((z) => Math.min(25, z * 1.35))}>
            <ZoomIn size={14} />
          </button>
          <button className="icon-btn" title="Zoom out" onClick={() => setZoom((z) => Math.max(0.65, z / 1.35))}>
            <ZoomOut size={14} />
          </button>
          <button className="icon-btn" title="Reset view" onClick={() => { setZoom(1); setPan({ x: 0, y: 0 }); }}>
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
          onPointerCancel={(e) => {
            pointersRef.current.delete(e.pointerId);
            if (pointersRef.current.size < 2) pinchRef.current = null;
            dragRef.current.down = false;
          }}
          onPointerLeave={() => {
            dragRef.current.down = false;
            setHovered(null);
          }}
          onWheel={handleWheel}
        />

        <div className="map-overlay-top">
          <div className="map-chip hide-mobile">
            Click to teleport · Shift+click star to play · Drag to pan · Scroll to zoom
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

