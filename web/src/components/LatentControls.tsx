import React, { useMemo, useState } from 'react';
import {
  BookmarkPlus,
  Compass,
  Dices,
  Flame,
  GitMerge,
  Home,
  Orbit,
  Shuffle,
  Sliders,
  Sparkles,
  Trash2,
  Undo2,
  Users,
  Zap,
} from 'lucide-react';
import { dot } from '../latent/math';
import type {
  ArchetypeListener,
  ClusterInfo,
  ConceptAxis,
  LatentBookmark,
  PcaAxis,
  Song,
  TasteFacet,
} from '../types';

type ControlTab = 'perturb' | 'axes' | 'teleport' | 'slerp' | 'bookmarks';

interface LatentControlsProps {
  activeVec: Float32Array;
  homeVec: Float32Array;
  tasteFacets: TasteFacet[];
  pcaAxes: PcaAxis[];
  conceptAxes: ConceptAxis[];
  clusters: ClusterInfo[];
  archetypes: ArchetypeListener[];
  songs: Song[];
  bookmarks: LatentBookmark[];
  currentSong: Song | null;
  canUndo: boolean;
  liveGravity: boolean;
  onPerturb: (epsilon: number) => void;
  onOrthogonalPerturb: (angleDeg: number) => void;
  onRepelCurrent: (strength: number) => void;
  onSteerAxis: (axisVec: number[], delta: number, label: string) => void;
  onSteerConcept: (axis: ConceptAxis, direction: 1 | -1, step: number) => void;
  onResetHome: () => void;
  onUndo: () => void;
  onToggleLiveGravity: () => void;
  onTeleportAntipode: () => void;
  onTeleportRandom: () => void;
  onTeleportCluster: (c: ClusterInfo) => void;
  onTeleportArchetype: (a: ArchetypeListener) => void;
  onTeleportSong: (s: Song) => void;
  onTeleportArtist: (artist: string) => void;
  onTeleportVector: (vec: Float32Array | number[], label: string) => void;
  onSlerpPreview: (targetVec: number[], t: number, label: string) => void;
  onVectorAlchemy: (plusSong: Song, minusSong: Song, alpha: number) => void;
  onSaveBookmark: (name: string, note: string) => void;
  onDeleteBookmark: (id: string) => void;
}

export const LatentControls: React.FC<LatentControlsProps> = ({
  activeVec,
  homeVec,
  tasteFacets,
  pcaAxes,
  conceptAxes,
  clusters,
  archetypes,
  songs,
  bookmarks,
  currentSong,
  canUndo,
  liveGravity,
  onPerturb,
  onOrthogonalPerturb,
  onRepelCurrent,
  onSteerAxis,
  onSteerConcept,
  onResetHome,
  onUndo,
  onToggleLiveGravity,
  onTeleportAntipode,
  onTeleportRandom,
  onTeleportCluster,
  onTeleportArchetype,
  onTeleportSong,
  onTeleportArtist,
  onTeleportVector,
  onSlerpPreview,
  onVectorAlchemy,
  onSaveBookmark,
  onDeleteBookmark,
}) => {
  const [tab, setTab] = useState<ControlTab>('perturb');
  const [epsilon, setEpsilon] = useState(0.25);
  const [orthoDeg, setOrthoDeg] = useState(25);
  const [axisStep, setAxisStep] = useState(0.32);
  const [axisMode, setAxisMode] = useState<'genre' | 'audio' | 'pca'>('genre');
  const [teleportQuery, setTeleportQuery] = useState('');

  const genreAxes = useMemo(
    () => conceptAxes.filter((a) => a.kind !== 'audio'),
    [conceptAxes],
  );
  const audioAxes = useMemo(
    () => conceptAxes.filter((a) => a.kind === 'audio'),
    [conceptAxes],
  );

  // Slerp state
  const [slerpTargetKey, setSlerpTargetKey] = useState<string>('antipode');
  const [slerpT, setSlerpT] = useState(0);

  // Alchemy state
  const [plusQuery, setPlusQuery] = useState('');
  const [minusQuery, setMinusQuery] = useState('');
  const [plusSong, setPlusSong] = useState<Song | null>(null);
  const [minusSong, setMinusSong] = useState<Song | null>(null);
  const [alpha, setAlpha] = useState(0.45);

  // Bookmark form
  const [bmName, setBmName] = useState('');
  const [bmNote, setBmNote] = useState('');

  const allArtists = useMemo(() => {
    const counts = new Map<string, number>();
    for (const s of songs) {
      counts.set(s.artist, (counts.get(s.artist) ?? 0) + 1);
    }
    return [...counts.entries()]
      .sort((a, b) => b[1] - a[1])
      .map(([a]) => a);
  }, [songs]);

  const teleportMatches = useMemo(() => {
    const q = teleportQuery.trim().toLowerCase();
    if (!q) return { songs: [] as Song[], artists: [] as string[] };
    const matchedSongs: Song[] = [];
    for (let i = 0; i < songs.length && matchedSongs.length < 6; i++) {
      const s = songs[i];
      if (s.title.toLowerCase().includes(q) || s.artist.toLowerCase().includes(q)) {
        matchedSongs.push(s);
      }
    }
    const matchedArtists: string[] = [];
    for (let i = 0; i < allArtists.length && matchedArtists.length < 5; i++) {
      if (allArtists[i].toLowerCase().includes(q)) {
        matchedArtists.push(allArtists[i]);
      }
    }
    return { songs: matchedSongs, artists: matchedArtists };
  }, [teleportQuery, songs, allArtists]);

  const slerpTargets = useMemo(() => {
    const list: { key: string; label: string; vec: number[] }[] = [
      { key: 'antipode', label: 'Antipode (Opposite of Home)', vec: Array.from(homeVec, (x) => -x) },
    ];
    for (const c of clusters) {
      list.push({ key: `c_${c.id}`, label: `Cluster: ${c.name}`, vec: c.centroid });
    }
    for (const a of archetypes) {
      list.push({ key: `a_${a.id}`, label: `Listener: ${a.name}`, vec: a.vector });
    }
    return list;
  }, [homeVec, clusters, archetypes]);

  const plusMatches = useMemo(() => {
    const q = plusQuery.trim().toLowerCase();
    if (!q) return [];
    const out: Song[] = [];
    for (let i = 0; i < songs.length && out.length < 5; i++) {
      const s = songs[i];
      if (s.title.toLowerCase().includes(q) || s.artist.toLowerCase().includes(q)) out.push(s);
    }
    return out;
  }, [plusQuery, songs]);

  const minusMatches = useMemo(() => {
    const q = minusQuery.trim().toLowerCase();
    if (!q) return [];
    const out: Song[] = [];
    for (let i = 0; i < songs.length && out.length < 5; i++) {
      const s = songs[i];
      if (s.title.toLowerCase().includes(q) || s.artist.toLowerCase().includes(q)) out.push(s);
    }
    return out;
  }, [minusQuery, songs]);

  const handleSlerpChange = (val: number) => {
    setSlerpT(val);
    const tgt = slerpTargets.find((x) => x.key === slerpTargetKey);
    if (tgt) {
      onSlerpPreview(tgt.vec, val, `Slerp ${Math.round(val * 100)}% → ${tgt.label}`);
    }
  };

  const renderProjBar = (vec: number[]) => {
    const p = Math.max(-0.8, Math.min(0.8, dot(activeVec, vec)));
    const pct = Math.abs(p / 0.8) * 50;
    const left = p >= 0 ? 50 : 50 - pct;
    return (
      <div className="proj-bar-wrap">
        <div className="proj-bar-mid" />
        <div
          className="proj-bar-fill"
          style={{
            left: `${left}%`,
            width: `${pct}%`,
            background: p >= 0 ? '#38bdf8' : '#f472b6',
          }}
        />
      </div>
    );
  };

  return (
    <div className="pane">
      <div className="pane-header">
        <div className="pane-title">
          <Orbit size={14} color="#a78bfa" />
          Latent Tuner Controls
        </div>
        <div style={{ display: 'flex', gap: 5 }}>
          <button className="btn sm" disabled={!canUndo} onClick={onUndo} title="Step back">
            <Undo2 size={12} /> Undo
          </button>
          <button className="btn sm" onClick={onResetHome} title="Return to your home user vector">
            <Home size={12} /> Home
          </button>
        </div>
      </div>

      <div className="tab-row">
        <button className={`tab-btn ${tab === 'perturb' ? 'active' : ''}`} onClick={() => setTab('perturb')}>
          Perturb
        </button>
        <button className={`tab-btn ${tab === 'axes' ? 'active' : ''}`} onClick={() => setTab('axes')}>
          Axes
        </button>
        <button className={`tab-btn ${tab === 'teleport' ? 'active' : ''}`} onClick={() => setTab('teleport')}>
          Teleport
        </button>
        <button className={`tab-btn ${tab === 'slerp' ? 'active' : ''}`} onClick={() => setTab('slerp')}>
          Bridge
        </button>
        <button className={`tab-btn ${tab === 'bookmarks' ? 'active' : ''}`} onClick={() => setTab('bookmarks')}>
          Saved
        </button>
      </div>

      <div className="pane-body">
        {tab === 'perturb' && (
          <>
            <div className="control-card">
              <h4>
                <span><Sparkles size={13} style={{ verticalAlign: -2, marginRight: 5 }} />Hypersphere Perturbation</span>
              </h4>
              <p className="control-desc">
                Nudge your 256-D user vector along random or strictly orthogonal directions on S²⁵⁵ to discover adjacent or unexpected neighborhoods.
              </p>

              <div className="slider-row">
                <div className="slider-header">
                  <span>Gaussian Drift Radius (ε)</span>
                  <span className="slider-val">{epsilon.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.05}
                  max={0.8}
                  step={0.05}
                  value={epsilon}
                  onChange={(e) => setEpsilon(Number(e.target.value))}
                />
              </div>

              <div className="btn-grid" style={{ marginBottom: 12 }}>
                <button className="btn primary" onClick={() => onPerturb(epsilon)}>
                  <Dices size={14} /> Perturb
                </button>
                <button
                  className="btn danger"
                  disabled={!currentSong}
                  onClick={() => onRepelCurrent(Math.max(0.2, epsilon))}
                  title="Push your vector away from the currently playing track"
                >
                  <Zap size={14} /> Push Away
                </button>
              </div>

              <div className="slider-row">
                <div className="slider-header">
                  <span>Orthogonal Step Angle (θ⊥)</span>
                  <span className="slider-val">{orthoDeg}°</span>
                </div>
                <input
                  type="range"
                  min={5}
                  max={75}
                  step={5}
                  value={orthoDeg}
                  onChange={(e) => setOrthoDeg(Number(e.target.value))}
                />
              </div>
              <button
                className="btn"
                style={{ width: '100%' }}
                onClick={() => onOrthogonalPerturb(orthoDeg)}
              >
                <Compass size={14} /> Step Orthogonal ({orthoDeg}°) — Escape Echo Chamber
              </button>
            </div>

            <div className="control-card">
              <h4>
                <span><Flame size={13} style={{ verticalAlign: -2, marginRight: 5 }} />Live Feedback Gravity</span>
                <button
                  className={`toggle-pill ${liveGravity ? 'on' : ''}`}
                  onClick={onToggleLiveGravity}
                >
                  {liveGravity ? 'ON' : 'OFF'}
                </button>
              </h4>
              <p className="control-desc" style={{ marginBottom: 0 }}>
                When enabled, liking a track pulls your active cursor 12% closer along the geodesic; disliking pushes you away so your recommendations adapt in real time.
              </p>
            </div>

            {tasteFacets.length > 0 && (
              <div className="control-card">
                <h4>Your Taste Facets (Sub-Homes)</h4>
                <p className="control-desc">
                  Start exploring from one of the distinct musical facets inside your YouTube Music library.
                </p>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
                  {tasteFacets.map((f) => (
                    <button
                      key={f.id}
                      className="btn sm"
                      style={{ justifyContent: 'space-between', textAlign: 'left', padding: '6px 9px' }}
                      onClick={() => onTeleportVector(f.vector, `Facet: ${f.name}`)}
                    >
                      <div>
                        <div style={{ fontWeight: 600 }}>{f.name}</div>
                        <div style={{ fontSize: 10, color: '#8b9bb8', fontWeight: 400 }}>
                          {f.topArtists.slice(0, 3).join(', ')}
                        </div>
                      </div>
                      <span style={{ fontFamily: 'var(--mono)', fontSize: 10, color: '#5d6d89' }}>
                        {f.count}
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="control-card">
              <h4>Quick Jumps</h4>
              <div className="btn-grid">
                <button className="btn" onClick={onTeleportRandom}>
                  <Shuffle size={13} /> Random Point
                </button>
                <button className="btn danger" onClick={onTeleportAntipode}>
                  <Orbit size={13} /> Antipode (−u)
                </button>
              </div>
            </div>
          </>
        )}

        {tab === 'axes' && (
          <>
            <div className="control-card">
              <div style={{ display: 'flex', gap: 5, marginBottom: 10 }}>
                <button
                  className={`btn sm ${axisMode === 'genre' ? 'primary' : ''}`}
                  style={{ flex: 1 }}
                  onClick={() => setAxisMode('genre')}
                >
                  <Sliders size={11} /> Genres ({genreAxes.length})
                </button>
                {audioAxes.length > 0 && (
                  <button
                    className={`btn sm ${axisMode === 'audio' ? 'primary' : ''}`}
                    style={{ flex: 1 }}
                    onClick={() => setAxisMode('audio')}
                  >
                    Audio ({audioAxes.length})
                  </button>
                )}
                <button
                  className={`btn sm ${axisMode === 'pca' ? 'primary' : ''}`}
                  style={{ flex: 1 }}
                  onClick={() => setAxisMode('pca')}
                >
                  PCA ({pcaAxes.length})
                </button>
              </div>
              <div className="slider-row" style={{ marginBottom: 2 }}>
                <div className="slider-header">
                  <span>{axisMode === 'pca' ? 'PCA Step Size (δ)' : 'Geodesic Blend Step'}</span>
                  <span className="slider-val">{Math.round(axisStep * 100)}%</span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={0.65}
                  step={0.05}
                  value={axisStep}
                  onChange={(e) => setAxisStep(Number(e.target.value))}
                />
              </div>
            </div>

            <div className="control-card">
              {axisMode !== 'pca'
                ? (axisMode === 'audio' ? audioAxes : genreAxes).map((ax) => (
                    <div className="axis-row" key={ax.id}>
                      <div>
                        <div className="axis-label">
                          {ax.name}{' '}
                          <span style={{ fontSize: 10, color: '#5d6d89', fontFamily: 'var(--mono)' }}>
                            AUC {ax.auc.toFixed(2)}
                          </span>
                        </div>
                        <div className="axis-poles">{ax.examples[0] ?? ''}</div>
                        {renderProjBar(ax.centroid ?? ax.vector)}
                      </div>
                      <div className="axis-btns">
                        <button
                          className="nudge-btn"
                          title={`Move away from ${ax.name}`}
                          onClick={() => onSteerConcept(ax, -1, axisStep)}
                        >
                          −
                        </button>
                        <button
                          className="nudge-btn"
                          title={`Blend toward ${ax.name}`}
                          onClick={() => onSteerConcept(ax, 1, axisStep)}
                        >
                          +
                        </button>
                      </div>
                    </div>
                  ))
                : pcaAxes.slice(0, 16).map((ax) => (
                    <div className="axis-row" key={ax.id}>
                      <div>
                        <div className="axis-label">
                          {ax.name}{' '}
                          <span style={{ fontSize: 10, color: '#5d6d89', fontFamily: 'var(--mono)' }}>
                            {(ax.variance * 100).toFixed(1)}% var
                          </span>
                        </div>
                        <div className="axis-poles">
                          <span style={{ color: '#f472b6' }}>− {ax.neg.label}</span> ·{' '}
                          <span style={{ color: '#38bdf8' }}>+ {ax.pos.label}</span>
                        </div>
                        {renderProjBar(ax.vector)}
                      </div>
                      <div className="axis-btns">
                        <button
                          className="nudge-btn"
                          title={`Steer toward ${ax.neg.label}`}
                          onClick={() => onSteerAxis(ax.vector, -axisStep, `${ax.name} → ${ax.neg.label}`)}
                        >
                          −
                        </button>
                        <button
                          className="nudge-btn"
                          title={`Steer toward ${ax.pos.label}`}
                          onClick={() => onSteerAxis(ax.vector, axisStep, `${ax.name} → ${ax.pos.label}`)}
                        >
                          +
                        </button>
                      </div>
                    </div>
                  ))}
            </div>
          </>
        )}

        {tab === 'teleport' && (
          <>
            <div className="control-card">
              <h4>Jump to Song or Artist</h4>
              <input
                className="input"
                placeholder="Search any song or artist to teleport..."
                value={teleportQuery}
                onChange={(e) => setTeleportQuery(e.target.value)}
              />
              {teleportMatches.artists.length > 0 && (
                <div style={{ marginTop: 8 }}>
                  <div style={{ fontSize: 10, color: '#5d6d89', marginBottom: 4 }}>ARTIST CENTROIDS</div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
                    {teleportMatches.artists.map((a) => (
                      <button
                        key={a}
                        className="btn sm"
                        onClick={() => {
                          onTeleportArtist(a);
                          setTeleportQuery('');
                        }}
                      >
                        {a}
                      </button>
                    ))}
                  </div>
                </div>
              )}
              {teleportMatches.songs.length > 0 && (
                <div style={{ marginTop: 8, display: 'flex', flexDirection: 'column', gap: 4 }}>
                  <div style={{ fontSize: 10, color: '#5d6d89' }}>SONGS</div>
                  {teleportMatches.songs.map((s) => (
                    <button
                      key={s.id}
                      className="nav-playlist-item"
                      style={{ background: 'var(--bg)', padding: '6px 8px' }}
                      onClick={() => {
                        onTeleportSong(s);
                        setTeleportQuery('');
                      }}
                    >
                      <span className="nav-playlist-name">
                        <strong>{s.title}</strong> · {s.artist}
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>

            <div className="control-card">
              <h4>Extreme Coordinates</h4>
              <div className="btn-grid">
                <button className="btn danger" onClick={onTeleportAntipode}>
                  Antipode (−u_home)
                </button>
                <button className="btn" onClick={onTeleportRandom}>
                  Random S²⁵⁵ Point
                </button>
              </div>
            </div>

            <div className="control-card">
              <h4><Users size={13} style={{ verticalAlign: -2, marginRight: 5 }} />Archetypal Listeners (Real Cohort)</h4>
              <p className="control-desc">
                Step into the shoes of clustered listener embeddings from the multi-user training dataset.
              </p>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                {archetypes.map((a) => (
                  <button
                    key={a.id}
                    className="btn sm"
                    style={{ justifyContent: 'space-between', textAlign: 'left', padding: '7px 10px' }}
                    onClick={() => onTeleportArchetype(a)}
                  >
                    <div>
                      <div style={{ fontWeight: 600 }}>{a.name}</div>
                      <div style={{ fontSize: 10, color: '#8b9bb8', fontWeight: 400 }}>
                        {a.topArtists.slice(0, 3).join(', ')}
                      </div>
                    </div>
                    <span style={{ fontFamily: 'var(--mono)', fontSize: 10, color: '#5d6d89' }}>
                      n={a.cohortSize}
                    </span>
                  </button>
                ))}
              </div>
            </div>

            <div className="control-card">
              <h4>Musical Clusters</h4>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                {clusters.map((c) => (
                  <button key={c.id} className="legend-item" onClick={() => onTeleportCluster(c)}>
                    <span className="legend-dot" style={{ background: c.color }} />
                    {c.name}
                  </button>
                ))}
              </div>
            </div>
          </>
        )}

        {tab === 'slerp' && (
          <>
            <div className="control-card">
              <h4>
                <span><GitMerge size={13} style={{ verticalAlign: -2, marginRight: 5 }} />Geodesic Bridge (Slerp)</span>
              </h4>
              <p className="control-desc">
                Interpolate smoothly along the great-circle arc on S²⁵⁵ from your Home Vector to any destination.
              </p>
              <select
                className="input"
                value={slerpTargetKey}
                onChange={(e) => {
                  setSlerpTargetKey(e.target.value);
                  setSlerpT(0);
                }}
                style={{ marginBottom: 10 }}
              >
                {slerpTargets.map((t) => (
                  <option key={t.key} value={t.key}>
                    {t.label}
                  </option>
                ))}
              </select>

              <div className="slider-row">
                <div className="slider-header">
                  <span>Home (0%) → Target (100%)</span>
                  <span className="slider-val">{Math.round(slerpT * 100)}%</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.02}
                  value={slerpT}
                  onChange={(e) => handleSlerpChange(Number(e.target.value))}
                />
              </div>
            </div>

            <div className="control-card">
              <h4>Song Vector Alchemy (u + α(A − B))</h4>
              <p className="control-desc">
                Steer from your current position by adding the sonic direction of Song A minus Song B.
              </p>
              <div style={{ marginBottom: 8 }}>
                <div style={{ fontSize: 11, color: '#34d399', marginBottom: 3 }}>+ MORE LIKE (Song A)</div>
                <input
                  className="input"
                  placeholder={plusSong ? `${plusSong.title} — ${plusSong.artist}` : 'Search Song A...'}
                  value={plusQuery}
                  onChange={(e) => setPlusQuery(e.target.value)}
                />
                {plusMatches.map((s) => (
                  <button
                    key={s.id}
                    className="nav-playlist-item"
                    onClick={() => {
                      setPlusSong(s);
                      setPlusQuery('');
                    }}
                  >
                    <span className="nav-playlist-name">{s.title} — {s.artist}</span>
                  </button>
                ))}
              </div>

              <div style={{ marginBottom: 8 }}>
                <div style={{ fontSize: 11, color: '#fb7185', marginBottom: 3 }}>− LESS LIKE (Song B)</div>
                <input
                  className="input"
                  placeholder={minusSong ? `${minusSong.title} — ${minusSong.artist}` : 'Search Song B...'}
                  value={minusQuery}
                  onChange={(e) => setMinusQuery(e.target.value)}
                />
                {minusMatches.map((s) => (
                  <button
                    key={s.id}
                    className="nav-playlist-item"
                    onClick={() => {
                      setMinusSong(s);
                      setMinusQuery('');
                    }}
                  >
                    <span className="nav-playlist-name">{s.title} — {s.artist}</span>
                  </button>
                ))}
              </div>

              <div className="slider-row">
                <div className="slider-header">
                  <span>Blend Weight (α)</span>
                  <span className="slider-val">{alpha.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={1.2}
                  step={0.05}
                  value={alpha}
                  onChange={(e) => setAlpha(Number(e.target.value))}
                />
              </div>

              <button
                className="btn primary"
                style={{ width: '100%' }}
                disabled={!plusSong || !minusSong}
                onClick={() => {
                  if (plusSong && minusSong) onVectorAlchemy(plusSong, minusSong, alpha);
                }}
              >
                Apply Vector Arithmetic
              </button>
            </div>
          </>
        )}

        {tab === 'bookmarks' && (
          <>
            <div className="control-card">
              <h4>
                <span><BookmarkPlus size={13} style={{ verticalAlign: -2, marginRight: 5 }} />Save Current Coordinate</span>
              </h4>
              <input
                className="input"
                placeholder="Name (e.g. Late Night Breakcore Jazz)"
                value={bmName}
                onChange={(e) => setBmName(e.target.value)}
                style={{ marginBottom: 7 }}
              />
              <input
                className="input"
                placeholder="Optional note..."
                value={bmNote}
                onChange={(e) => setBmNote(e.target.value)}
                style={{ marginBottom: 9 }}
              />
              <button
                className="btn primary"
                style={{ width: '100%' }}
                disabled={!bmName.trim()}
                onClick={() => {
                  onSaveBookmark(bmName.trim(), bmNote.trim());
                  setBmName('');
                  setBmNote('');
                }}
              >
                Save 256-D Bookmark
              </button>
            </div>

            <div className="control-card">
              <h4>Saved Latent Bookmarks ({bookmarks.length})</h4>
              {bookmarks.length === 0 ? (
                <p className="control-desc" style={{ marginBottom: 0 }}>
                  No bookmarks yet. Explore latent space and save coordinates you love—they sync across devices via DynamoDB.
                </p>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  {bookmarks.map((bm) => (
                    <div
                      key={bm.id}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        gap: 8,
                        background: 'var(--bg)',
                        padding: '8px 10px',
                        borderRadius: 8,
                        border: '1px solid var(--border)',
                      }}
                    >
                      <button
                        style={{
                          background: 'none',
                          border: 'none',
                          textAlign: 'left',
                          flex: 1,
                          padding: 0,
                        }}
                        onClick={() => onTeleportVector(bm.vector, `Bookmark: ${bm.name}`)}
                      >
                        <div style={{ fontWeight: 600, fontSize: 12.5 }}>{bm.name}</div>
                        {bm.note && <div style={{ fontSize: 11, color: '#8b9bb8' }}>{bm.note}</div>}
                      </button>
                      <button
                        className="icon-btn"
                        title="Delete bookmark"
                        onClick={() => onDeleteBookmark(bm.id)}
                      >
                        <Trash2 size={14} />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
};
