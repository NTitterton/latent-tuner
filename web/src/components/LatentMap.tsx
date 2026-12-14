import React, { useEffect, useRef, useState } from 'react';
import { LocateFixed, RotateCcw, ZoomIn, ZoomOut } from 'lucide-react';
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
  const [hovered, setHovered] = useState<{ song: Song; sx: number; sy: number } | null>(null);
  const dragRef = useRef<{ down: boolean; moved: boolean; startX: number; startY: number; panX: number; panY: number }>({
    down: false,
    moved: false,
    startX: 0,
    startY: 0,
    panX: 0,
    panY: 0,
  });

  const clusterColor = (cid: number) => clusters[cid]?.color ?? '#38bdf8';

  const toScreen = (mx: number, my: number, w: number, h: number) => {
    const scale = Math.min(w, h) * 0.44 * zoom;
    return {
      sx: w * 0.5 + (mx + pan.x) * scale,
      sy: h * 0.5 - (my + pan.y) * scale,
    };
  };

  const toMap = (sx: number, sy: number, w: number, h: number) => {
    const scale = Math.min(w, h) * 0.44 * zoom;
    return {
      mx: (sx - w * 0.5) / scale - pan.x,
      my: -(sy - h * 0.5) / scale - pan.y,
    };
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;

    const dpr = window.devicePixelRatio || 1;
    const w = wrap.clientWidth;
    const h = wrap.clientHeight;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Subtle radar grid
    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.06)';
    ctx.lineWidth = 1;
    const center = toScreen(0, 0, w, h);
    const unitR = Math.min(w, h) * 0.44 * zoom;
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

    const topRecIds = new Set(topRecs.slice(0, 14).map((r) => r.song.id));

    // Draw all catalog songs
    for (let i = 0; i < songs.length; i++) {
      const s = songs[i];
      const { sx, sy } = toScreen(s.x, s.y, w, h);
      if (sx < -10 || sx > w + 10 || sy < -10 || sy > h + 10) continue;

      const isLiked = s.isLiked || likedVideoIds.has(s.videoId);
      const isRec = topRecIds.has(s.id);
      const isPlaying = s.videoId === currentVideoId;

      ctx.fillStyle = clusterColor(s.cluster);
      ctx.globalAlpha = isRec || isLiked || isPlaying ? 0.95 : 0.42;
      const radius = isPlaying ? 5.2 : isRec ? 3.5 : isLiked ? 2.9 : 1.9;

      ctx.beginPath();
      ctx.arc(sx, sy, radius, 0, Math.PI * 2);
      ctx.fill();

      if (isLiked) {
        ctx.globalAlpha = 0.85;
        ctx.strokeStyle = '#fbbf24';
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(sx, sy, radius + 2, 0, Math.PI * 2);
        ctx.stroke();
      }
      if (isPlaying) {
        ctx.globalAlpha = 1;
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(sx, sy, radius + 3.5, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;

    // Draw radial affinity lines from active cursor to top 10 recs
    const activeSc = toScreen(activePos.x, activePos.y, w, h);
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.25)';
    ctx.lineWidth = 1;
    for (const r of topRecs.slice(0, 10)) {
      const sp = toScreen(r.song.x, r.song.y, w, h);
      ctx.beginPath();
      ctx.moveTo(activeSc.sx, activeSc.sy);
      ctx.lineTo(sp.sx, sp.sy);
      ctx.stroke();
    }

    // Draw movement breadcrumb trail
    if (trail.length > 1) {
      ctx.strokeStyle = 'rgba(167, 139, 250, 0.72)';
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

    // Home vector beacon
    const homeSc = toScreen(homePos.x, homePos.y, w, h);
    ctx.strokeStyle = '#f472b6';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(homeSc.sx, homeSc.sy, 8, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = '#f472b6';
    ctx.beginPath();
    ctx.arc(homeSc.sx, homeSc.sy, 3.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = '600 10px ui-monospace, monospace';
    ctx.fillText('HOME', homeSc.sx + 10, homeSc.sy + 3);

    // Active tuned user vector crosshair
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(activeSc.sx, activeSc.sy, 11, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(activeSc.sx - 16, activeSc.sy);
    ctx.lineTo(activeSc.sx - 6, activeSc.sy);
    ctx.moveTo(activeSc.sx + 6, activeSc.sy);
    ctx.lineTo(activeSc.sx + 16, activeSc.sy);
    ctx.moveTo(activeSc.sx, activeSc.sy - 16);
    ctx.lineTo(activeSc.sx, activeSc.sy - 6);
    ctx.moveTo(activeSc.sx, activeSc.sy + 6);
    ctx.lineTo(activeSc.sx, activeSc.sy + 16);
    ctx.stroke();
    ctx.fillStyle = '#38bdf8';
    ctx.beginPath();
    ctx.arc(activeSc.sx, activeSc.sy, 3.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = '700 10px ui-monospace, monospace';
    ctx.fillText('YOU', activeSc.sx + 14, activeSc.sy - 8);
  }, [songs, clusters, homePos, activePos, trail, topRecs, likedVideoIds, currentVideoId, zoom, pan]);

  const findNearestSong = (sx: number, sy: number): Song | null => {
    const wrap = wrapRef.current;
    if (!wrap) return null;
    const w = wrap.clientWidth;
    const h = wrap.clientHeight;
    let best: Song | null = null;
    let bestD2 = 144; // 12px radius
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

    if (dragRef.current.down) {
      const dx = e.clientX - dragRef.current.startX;
      const dy = e.clientY - dragRef.current.startY;
      if (Math.abs(dx) + Math.abs(dy) > 4) {
        dragRef.current.moved = true;
        const scale = Math.min(rect.width, rect.height) * 0.44 * zoom;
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
    const wasDrag = dragRef.current.moved;
    dragRef.current.down = false;
    if (wasDrag) return;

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
    setZoom((z) => Math.max(0.65, Math.min(8, z * factor)));
  };

  return (
    <div className="pane">
      <div className="pane-header">
        <div className="pane-title">
          <LocateFixed size={14} color="#38bdf8" />
          256-D Latent Constellation (2D Projection)
        </div>
        <div style={{ display: 'flex', gap: 4 }}>
          <button className="icon-btn" title="Zoom in" onClick={() => setZoom((z) => Math.min(8, z * 1.25))}>
            <ZoomIn size={14} />
          </button>
          <button className="icon-btn" title="Zoom out" onClick={() => setZoom((z) => Math.max(0.65, z / 1.25))}>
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
          onPointerLeave={() => {
            dragRef.current.down = false;
            setHovered(null);
          }}
          onWheel={handleWheel}
        />

        <div className="map-overlay-top">
          <div className="map-chip">
            Click anywhere to teleport · Shift+click star to play · Drag to pan · Scroll to zoom
          </div>
          <div className="map-chip">
            <span style={{ color: '#fbbf24' }}>●</span> Liked
            <span style={{ color: '#f472b6' }}>◉</span> Home
            <span style={{ color: '#38bdf8' }}>⊕</span> You
          </div>
        </div>

        {hovered && (
          <div
            className="map-tooltip"
            style={{
              left: Math.min(hovered.sx + 14, (wrapRef.current?.clientWidth ?? 400) - 245),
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
