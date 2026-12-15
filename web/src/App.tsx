import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  BarChart3,
  Cloud,
  CloudOff,
  Compass,
  Crosshair,
  Heart,
  ListMusic,
  ListPlus,
  Play,
  Plus,
  Search,
  Sparkles,
  ThumbsDown,
  Trash2,
  X,
} from 'lucide-react';
import {
  apiCreateBookmark,
  apiCreatePlaylist,
  apiDeleteBookmark,
  apiDeletePlaylist,
  apiUpdatePlaylist,
  fetchUserState,
  saveLocalFallback,
  syncCursor,
  syncFeedback,
} from './api/client';
import { LatentControls } from './components/LatentControls';
import { LatentMap } from './components/LatentMap';
import { YouTubePlayerBar, type YouTubePlayerHandle } from './components/YouTubePlayerBar';
import {
  antipode,
  centroid,
  cosineAngleDeg,
  dot,
  getSongVector,
  normalize,
  orthogonalPerturb,
  perturb,
  projectVectorTo2D,
  randomUnitVector,
  rankCatalog,
  repel,
  slerp,
  steerAlongAxis,
  unpackEmbeddingsInt8,
  vectorArithmetic,
  vectorFrom2DClick,
} from './latent/math';
import type {
  ArchetypeListener,
  ClusterInfo,
  CustomPlaylist,
  LatentBookmark,
  Song,
  SpaceData,
  TrailPoint,
} from './types';

type NavView = 'explorer' | 'playlists' | 'liked' | 'search';

export const App: React.FC = () => {
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [songs, setSongs] = useState<Song[]>([]);
  const [space, setSpace] = useState<SpaceData | null>(null);
  const embeddingsRef = useRef<Float32Array>(new Float32Array(0));
  const [embReady, setEmbReady] = useState(false);

  // Active 256-D latent state
  const [activeVec, setActiveVec] = useState<Float32Array>(new Float32Array(0));
  const [trail, setTrail] = useState<TrailPoint[]>([]);
  const [statusLabel, setStatusLabel] = useState('Home Vector (Your YouTube Music Taste)');
  const [discoverMode, setDiscoverMode] = useState<'new_artists' | 'new_songs' | 'all'>('new_artists');
  const [liveGravity, setLiveGravity] = useState(false);

  // Synced user state (DynamoDB + local fallback)
  const [cloudSynced, setCloudSynced] = useState(false);
  const [likedIds, setLikedIds] = useState<Set<string>>(new Set());
  const [dislikedIds, setDislikedIds] = useState<Set<string>>(new Set());
  const [unlikedIds, setUnlikedIds] = useState<Set<string>>(new Set());
  const [customPlaylists, setCustomPlaylists] = useState<CustomPlaylist[]>([]);
  const [bookmarks, setBookmarks] = useState<LatentBookmark[]>([]);

  // Navigation & Player state
  const [nav, setNav] = useState<NavView>('explorer');
  const [mobilePane, setMobilePane] = useState<'map' | 'tuner' | 'nearby'>('map');
  const [selectedPlaylistId, setSelectedPlaylistId] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [showMetrics, setShowMetrics] = useState(false);
  const [playlistModalSong, setPlaylistModalSong] = useState<Song | null>(null);
  const [newPlaylistName, setNewPlaylistName] = useState('');

  // Audio queue
  const [queue, setQueue] = useState<Song[]>([]);
  const [queueIdx, setQueueIdx] = useState(-1);
  const [shuffle, setShuffle] = useState(false);
  const [repeat, setRepeat] = useState(false);

  const cursorSaveTimer = useRef<number | null>(null);
  const playerBarRef = useRef<YouTubePlayerHandle | null>(null);

  const songByVideoId = useMemo(() => {
    const m = new Map<string, Song>();
    for (const s of songs) m.set(s.videoId, s);
    return m;
  }, [songs]);

  const homeVec = useMemo(
    () => (space ? normalize(space.homeVector) : new Float32Array(0)),
    [space],
  );

  // Initial load: catalog + embeddings + remote user state
  useEffect(() => {
    let cancelled = false;
    async function boot() {
      try {
        const [songsRes, spaceRes, embRes, stateRes] = await Promise.all([
          fetch('/catalog/songs.json'),
          fetch('/catalog/space.json'),
          fetch('/catalog/embeddings.i8'),
          fetchUserState(),
        ]);
        if (!songsRes.ok || !spaceRes.ok || !embRes.ok) {
          throw new Error('Failed to load catalog artifacts');
        }
        const [songsJson, spaceJson, embBuf] = await Promise.all([
          songsRes.json() as Promise<Song[]>,
          spaceRes.json() as Promise<SpaceData>,
          embRes.arrayBuffer(),
        ]);
        if (cancelled) return;

        const unpacked = unpackEmbeddingsInt8(embBuf);
        embeddingsRef.current = unpacked.embeddings;

        const home = normalize(spaceJson.homeVector);
        const remote = stateRes.state;
        const startVec =
          remote.cursor?.activeVector && remote.cursor.activeVector.length === spaceJson.dim
            ? normalize(remote.cursor.activeVector)
            : home;

        // Seed liked set with Nick's imported YT Music likes + any synced overrides
        const mergedLikes = new Set<string>(remote.likes);
        const dislikedSet = new Set<string>(remote.dislikes);
        const unlikedSet = new Set<string>(remote.unliked ?? []);
        for (const s of songsJson) {
          if (s.isLiked && !dislikedSet.has(s.videoId) && !unlikedSet.has(s.videoId)) {
            mergedLikes.add(s.videoId);
          }
        }

        const startPos = projectVectorTo2D(startVec, unpacked.embeddings, songsJson, spaceJson.dim);
        const restoredLabel =
          remote.cursor?.statusLabel ||
          (cosineAngleDeg(startVec, home) > 2
            ? 'Restored Latent Position'
            : 'Home Vector (Your YouTube Music Taste)');

        setSongs(songsJson);
        setSpace(spaceJson);
        setEmbReady(true);
        setActiveVec(startVec);
        setStatusLabel(restoredLabel);
        setTrail([{ x: startPos.x, y: startPos.y, label: restoredLabel, vector: startVec }]);
        setLikedIds(mergedLikes);
        setDislikedIds(dislikedSet);
        setUnlikedIds(unlikedSet);
        setCustomPlaylists(remote.playlists);
        setBookmarks(remote.bookmarks);
        setCloudSynced(stateRes.synced);
        if (remote.cursor) {
          setLiveGravity(remote.cursor.liveGravity);
          if (
            remote.cursor.discoverMode === 'new_artists' ||
            remote.cursor.discoverMode === 'new_songs' ||
            remote.cursor.discoverMode === 'all'
          ) {
            setDiscoverMode(remote.cursor.discoverMode);
          } else {
            setDiscoverMode(remote.cursor.discoverOnly ? 'new_artists' : 'all');
          }
        }
        setLoading(false);
      } catch (err) {
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : 'Unknown load error');
          setLoading(false);
        }
      }
    }
    boot();
    return () => {
      cancelled = true;
    };
  }, []);

  // Persist local cache whenever user state changes
  useEffect(() => {
    if (loading || activeVec.length === 0) return;
    saveLocalFallback({
      userId: 'nick',
      likes: [...likedIds],
      dislikes: [...dislikedIds],
      unliked: [...unlikedIds],
      playlists: customPlaylists,
      bookmarks,
      cursor: {
        activeVector: Array.from(activeVec),
        liveGravity,
        discoverOnly: discoverMode !== 'all',
        discoverMode,
        statusLabel,
      },
    });
  }, [loading, likedIds, dislikedIds, unlikedIds, customPlaylists, bookmarks, activeVec, liveGravity, discoverMode, statusLabel]);

  // Debounced cursor sync to DynamoDB
  const scheduleCursorSync = useCallback(
    (
      vec: Float32Array,
      grav: boolean,
      dMode: 'new_artists' | 'new_songs' | 'all',
      label: string,
    ) => {
      if (cursorSaveTimer.current) window.clearTimeout(cursorSaveTimer.current);
      cursorSaveTimer.current = window.setTimeout(() => {
        syncCursor({
          activeVector: Array.from(vec, (x) => Number(x.toFixed(5))),
          liveGravity: grav,
          discoverOnly: dMode !== 'all',
          discoverMode: dMode,
          statusLabel: label,
        }).then((ok) => {
          if (ok) setCloudSynced(true);
        });
      }, 900);
    },
    [],
  );

  const dim = space?.dim ?? 256;

  const homePos = useMemo(() => {
    if (!embReady || homeVec.length === 0) return { x: 0, y: 0 };
    return projectVectorTo2D(homeVec, embeddingsRef.current, songs, dim);
  }, [embReady, homeVec, songs, dim]);

  const activePos = useMemo(() => {
    if (!embReady || activeVec.length === 0) return { x: 0, y: 0 };
    return projectVectorTo2D(activeVec, embeddingsRef.current, songs, dim);
  }, [embReady, activeVec, songs, dim]);

  const knownArtists = useMemo(() => {
    const set = new Set<string>();
    for (const s of songs) {
      if (s.inLibrary || s.isLiked || likedIds.has(s.videoId)) {
        for (const part of s.artist.split(',')) {
          const clean = part.trim().toLowerCase();
          if (clean) set.add(clean);
        }
      }
    }
    return set;
  }, [songs, likedIds]);

  const rankedRecs = useMemo(() => {
    if (!embReady || activeVec.length === 0) return [];
    return rankCatalog(activeVec, homeVec, embeddingsRef.current, songs, dim, {
      topK: 80,
      discoverOnly: discoverMode !== 'all',
      newArtistsOnly: discoverMode === 'new_artists',
      knownArtists,
      likedVideoIds: likedIds,
      dislikedVideoIds: dislikedIds,
      maxPerArtist: 2,
    });
  }, [embReady, activeVec, homeVec, songs, dim, discoverMode, knownArtists, likedIds, dislikedIds]);

  const homeSimilarity = useMemo(
    () => (activeVec.length && homeVec.length ? dot(activeVec, homeVec) : 1),
    [activeVec, homeVec],
  );
  const homeAngleDeg = useMemo(
    () => (activeVec.length && homeVec.length ? cosineAngleDeg(activeVec, homeVec) : 0),
    [activeVec, homeVec],
  );

  const moveVector = useCallback(
    (nextVec: Float32Array, label: string, pushTrail = true) => {
      const unit = normalize(nextVec);
      setActiveVec(unit);
      setStatusLabel(label);
      if (pushTrail && embReady) {
        const pt = projectVectorTo2D(unit, embeddingsRef.current, songs, dim);
        setTrail((prev) => [...prev.slice(-24), { x: pt.x, y: pt.y, label, vector: unit }]);
      }
      scheduleCursorSync(unit, liveGravity, discoverMode, label);
    },
    [embReady, songs, dim, scheduleCursorSync, liveGravity, discoverMode],
  );

  const currentSong = queueIdx >= 0 && queueIdx < queue.length ? queue[queueIdx] : null;

  const playSongList = useCallback((list: Song[], startIndex: number) => {
    if (list.length === 0) return;
    const idx = Math.max(0, Math.min(startIndex, list.length - 1));
    setQueue(list);
    setQueueIdx(idx);
    // Call synchronously inside tap/click gesture so mobile Safari/Chrome allow playback!
    playerBarRef.current?.loadAndPlayNow(list[idx].videoId);
  }, []);

  const handleNext = useCallback(() => {
    if (queue.length === 0) {
      if (rankedRecs.length > 0) {
        playSongList(rankedRecs.map((r) => r.song), 0);
      }
      return;
    }
    if (shuffle) {
      const nextIdx = Math.floor(Math.random() * queue.length);
      setQueueIdx(nextIdx);
      playerBarRef.current?.loadAndPlayNow(queue[nextIdx].videoId);
    } else if (queueIdx + 1 < queue.length) {
      const nextIdx = queueIdx + 1;
      setQueueIdx(nextIdx);
      playerBarRef.current?.loadAndPlayNow(queue[nextIdx].videoId);
    } else if (rankedRecs.length > 0) {
      const nextBatch = rankedRecs.map((r) => r.song);
      playSongList(nextBatch, 0);
    }
  }, [queue, queueIdx, shuffle, rankedRecs, playSongList]);

  const handlePrev = useCallback(() => {
    if (queue.length === 0) return;
    const prevIdx = queueIdx > 0 ? queueIdx - 1 : 0;
    setQueueIdx(prevIdx);
    playerBarRef.current?.loadAndPlayNow(queue[prevIdx].videoId);
  }, [queue, queueIdx]);

  const handleLike = useCallback(
    (song: Song) => {
      const already = likedIds.has(song.videoId);
      const nextLiked = new Set(likedIds);
      const nextDisliked = new Set(dislikedIds);
      const nextUnliked = new Set(unlikedIds);
      if (already) {
        nextLiked.delete(song.videoId);
        if (song.isLiked) {
          nextUnliked.add(song.videoId);
          syncFeedback(song.videoId, 'unliked');
        } else {
          syncFeedback(song.videoId, 'none');
        }
      } else {
        nextLiked.add(song.videoId);
        nextDisliked.delete(song.videoId);
        nextUnliked.delete(song.videoId);
        syncFeedback(song.videoId, 'like');
        if (liveGravity && embReady) {
          const sv = getSongVector(embeddingsRef.current, song.id, dim);
          moveVector(slerp(activeVec, sv, 0.14), `Gravity pull → ${song.title}`);
        }
      }
      setLikedIds(nextLiked);
      setDislikedIds(nextDisliked);
      setUnlikedIds(nextUnliked);
    },
    [likedIds, dislikedIds, unlikedIds, liveGravity, embReady, dim, activeVec, moveVector],
  );

  const handleDislike = useCallback(
    (song: Song) => {
      const already = dislikedIds.has(song.videoId);
      const nextLiked = new Set(likedIds);
      const nextDisliked = new Set(dislikedIds);
      if (already) {
        nextDisliked.delete(song.videoId);
        syncFeedback(song.videoId, 'none');
      } else {
        nextDisliked.add(song.videoId);
        nextLiked.delete(song.videoId);
        syncFeedback(song.videoId, 'dislike');
        if (liveGravity && embReady) {
          const sv = getSongVector(embeddingsRef.current, song.id, dim);
          moveVector(repel(activeVec, sv, 0.2), `Gravity repel ← ${song.title}`);
        }
      }
      setLikedIds(nextLiked);
      setDislikedIds(nextDisliked);
    },
    [likedIds, dislikedIds, liveGravity, embReady, dim, activeVec, moveVector],
  );

  // Merge imported YT Music playlists + custom DynamoDB playlists
  const allPlaylists = useMemo(() => {
    const imported: CustomPlaylist[] = (space?.importedPlaylists ?? []).map((p) => ({
      id: p.id,
      name: p.name,
      description: p.description,
      videoIds: p.songIds.map((sid) => songs[sid]?.videoId).filter(Boolean),
      source: 'ytm',
      createdAt: 0,
      updatedAt: 0,
    }));
    return [...customPlaylists, ...imported];
  }, [customPlaylists, space, songs]);

  const handleCreatePlaylist = async (name: string, initialVideoIds: string[] = []) => {
    const clean = name.trim();
    if (!clean) return;
    const remote = await apiCreatePlaylist(clean, initialVideoIds);
    const created: CustomPlaylist = remote ?? {
      id: `pl_${Date.now()}`,
      name: clean,
      description: '',
      videoIds: initialVideoIds,
      source: 'custom',
      createdAt: Math.floor(Date.now() / 1000),
      updatedAt: Math.floor(Date.now() / 1000),
    };
    setCustomPlaylists((prev) => [created, ...prev]);
    setNewPlaylistName('');
  };

  const handleAddSongToPlaylist = async (pl: CustomPlaylist, song: Song) => {
    if (pl.videoIds.includes(song.videoId)) {
      setPlaylistModalSong(null);
      return;
    }
    const updated: CustomPlaylist = {
      ...pl,
      videoIds: [...pl.videoIds, song.videoId],
      updatedAt: Math.floor(Date.now() / 1000),
    };
    setCustomPlaylists((prev) => prev.map((p) => (p.id === pl.id ? updated : p)));
    await apiUpdatePlaylist(updated);
    setPlaylistModalSong(null);
  };

  const handleRemoveSongFromPlaylist = async (pl: CustomPlaylist, videoId: string) => {
    const updated: CustomPlaylist = {
      ...pl,
      videoIds: pl.videoIds.filter((v) => v !== videoId),
      updatedAt: Math.floor(Date.now() / 1000),
    };
    setCustomPlaylists((prev) => prev.map((p) => (p.id === pl.id ? updated : p)));
    await apiUpdatePlaylist(updated);
  };

  const handleDeletePlaylist = async (plId: string) => {
    setCustomPlaylists((prev) => prev.filter((p) => p.id !== plId));
    if (selectedPlaylistId === plId) setSelectedPlaylistId(null);
    await apiDeletePlaylist(plId);
  };

  const handleTeleportPlaylist = (pl: CustomPlaylist) => {
    const vecs: Float32Array[] = [];
    for (const vid of pl.videoIds) {
      const s = songByVideoId.get(vid);
      if (s) vecs.push(getSongVector(embeddingsRef.current, s.id, dim));
    }
    if (vecs.length === 0) return;
    moveVector(centroid(vecs), `Playlist centroid: ${pl.name}`);
    setNav('explorer');
    setMobilePane('map');
  };

  const handleSaveBookmark = async (name: string, note: string) => {
    const payload = {
      name,
      note,
      vector: Array.from(activeVec, (x) => Number(x.toFixed(5))),
      x: activePos.x,
      y: activePos.y,
    };
    const remote = await apiCreateBookmark(payload);
    const created: LatentBookmark = remote ?? {
      id: `bm_${Date.now()}`,
      ...payload,
      createdAt: Math.floor(Date.now() / 1000),
    };
    setBookmarks((prev) => [created, ...prev]);
  };

  const handleDeleteBookmark = async (id: string) => {
    setBookmarks((prev) => prev.filter((b) => b.id !== id));
    await apiDeleteBookmark(id);
  };

  const searchResults = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return songs.slice(0, 60);
    const out: Song[] = [];
    for (let i = 0; i < songs.length && out.length < 100; i++) {
      const s = songs[i];
      if (
        s.title.toLowerCase().includes(q) ||
        s.artist.toLowerCase().includes(q) ||
        s.album.toLowerCase().includes(q) ||
        s.tags.some((t) => t.toLowerCase().includes(q))
      ) {
        out.push(s);
      }
    }
    return out;
  }, [searchQuery, songs]);

  const likedSongsList = useMemo(
    () => songs.filter((s) => likedIds.has(s.videoId)),
    [songs, likedIds],
  );

  if (loading) {
    return (
      <div style={{ height: '100vh', display: 'grid', placeItems: 'center', color: '#8b9bb8' }}>
        <div style={{ textAlign: 'center' }}>
          <div className="brand-dot" style={{ margin: '0 auto 14px', width: 36, height: 36 }} />
          <div style={{ fontSize: 15, fontWeight: 600, color: '#e6edf7' }}>Loading 256-D Latent Space…</div>
          <div style={{ fontSize: 12, marginTop: 4 }}>Unpacking quantized song embeddings & syncing user state</div>
        </div>
      </div>
    );
  }

  if (loadError || !space) {
    return (
      <div style={{ height: '100vh', display: 'grid', placeItems: 'center', color: '#fb7185' }}>
        <div>Failed to initialize Latent Tuner: {loadError}</div>
      </div>
    );
  }

  const renderSongRow = (
    song: Song,
    list: Song[],
    idx: number,
    score?: number,
    extraAction?: React.ReactNode,
  ) => {
    const isPlaying = currentSong?.videoId === song.videoId;
    const isLiked = likedIds.has(song.videoId);
    const isDisliked = dislikedIds.has(song.videoId);
    const isNew = !song.inLibrary && !isLiked;

    return (
      <div key={`${song.id}_${idx}`} className={`song-row ${isPlaying ? 'playing' : ''}`}>
        <div
          style={{ position: 'relative', cursor: 'pointer' }}
          onClick={() => playSongList(list, idx)}
          title="Play track"
        >
          <img className="song-thumb" src={song.thumb} alt={song.title} loading="lazy" referrerPolicy="no-referrer" />
        </div>
        <div className="song-meta" style={{ cursor: 'pointer' }} onClick={() => playSongList(list, idx)}>
          <div className="song-title">{song.title}</div>
          <div className="song-artist">{song.artist}</div>
          <div className="song-tags">
            {isNew && <span className="mini-tag new-badge">NEW</span>}
            {song.tags.slice(0, 2).map((t) => (
              <span key={t} className="mini-tag">{t}</span>
            ))}
          </div>
        </div>
        <div className="song-actions">
          {score !== undefined && (
            <span className="score-badge" title={`Cosine similarity: ${score.toFixed(3)}`}>
              {Math.round(score * 100)}%
            </span>
          )}
          <button
            className="icon-btn"
            title="Teleport cursor to this song"
            onClick={() => {
              moveVector(getSongVector(embeddingsRef.current, song.id, dim), `Song: ${song.title}`);
              setNav('explorer');
              setMobilePane('map');
            }}
          >
            <Crosshair size={14} />
          </button>
          <button
            className={`icon-btn ${isLiked ? 'liked' : ''}`}
            title="Like"
            onClick={() => handleLike(song)}
          >
            <Heart size={14} fill={isLiked ? 'currentColor' : 'none'} />
          </button>
          <button
            className={`icon-btn ${isDisliked ? 'disliked' : ''}`}
            title="Dislike"
            onClick={() => handleDislike(song)}
          >
            <ThumbsDown size={13} />
          </button>
          <button
            className="icon-btn"
            title="Add to playlist"
            onClick={() => setPlaylistModalSong(song)}
          >
            <ListPlus size={14} />
          </button>
          {extraAction}
        </div>
      </div>
    );
  };

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="brand">
          <div className="brand-dot" />
          <span>Latent Tuner</span>
          <span className="brand-sub">S²⁵⁵ · {songs.length.toLocaleString()} tracks</span>
        </div>

        <div className="hud-pills">
          <div className="pill cyan hide-mobile" title={statusLabel}>
            <Compass size={13} />
            <span style={{ maxWidth: 230, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
              {statusLabel}
            </span>
          </div>
          <div className="pill">
            Home Δ <strong>{homeAngleDeg.toFixed(1)}°</strong>
            <span className="hide-mobile"> (cos {homeSimilarity.toFixed(2)})</span>
          </div>
          <div className={`pill ${cloudSynced ? 'emerald' : 'amber'}`} title={cloudSynced ? 'Synced with AWS DynamoDB' : 'Local browser cache mode'}>
            {cloudSynced ? <Cloud size={13} /> : <CloudOff size={13} />}
            <span className="hide-mobile">{cloudSynced ? 'Synced' : 'Local'}</span>
          </div>
          <button className="pill-btn" onClick={() => setShowMetrics(true)} title="Model Metrics">
            <BarChart3 size={13} />
            <span className="hide-mobile">Model Metrics</span>
          </button>
        </div>
      </header>

      <div className="workspace">
        <aside className="nav-rail">
          <button className={`nav-btn ${nav === 'explorer' ? 'active' : ''}`} onClick={() => setNav('explorer')}>
            <Sparkles size={16} /> Latent Explorer
          </button>
          <button className={`nav-btn ${nav === 'playlists' ? 'active' : ''}`} onClick={() => setNav('playlists')}>
            <ListMusic size={16} /> Playlists
          </button>
          <button className={`nav-btn ${nav === 'liked' ? 'active' : ''}`} onClick={() => setNav('liked')}>
            <Heart size={16} /> Liked ({likedSongsList.length})
          </button>
          <button className={`nav-btn ${nav === 'search' ? 'active' : ''}`} onClick={() => setNav('search')}>
            <Search size={16} /> Search Catalog
          </button>

          <div className="nav-section-label">Your Playlists</div>
          {allPlaylists.map((pl) => (
            <button
              key={pl.id}
              className="nav-playlist-item"
              onClick={() => {
                setSelectedPlaylistId(pl.id);
                setNav('playlists');
              }}
            >
              <span className="nav-playlist-name">{pl.name}</span>
              <span className="nav-playlist-count">{pl.videoIds.length}</span>
            </button>
          ))}
        </aside>

        <main style={{ minHeight: 0, overflow: 'hidden' }}>
          {nav === 'explorer' && (
            <div className="explorer-mobile-wrap" style={{ height: '100%' }}>
              <div className="mobile-subtabs">
                <button
                  className={`mobile-subtab ${mobilePane === 'map' ? 'active' : ''}`}
                  onClick={() => setMobilePane('map')}
                >
                  <Compass size={13} /> Map
                </button>
                <button
                  className={`mobile-subtab ${mobilePane === 'tuner' ? 'active' : ''}`}
                  onClick={() => setMobilePane('tuner')}
                >
                  <Sparkles size={13} /> Tuner
                </button>
                <button
                  className={`mobile-subtab ${mobilePane === 'nearby' ? 'active' : ''}`}
                  onClick={() => setMobilePane('nearby')}
                >
                  <Play size={13} /> Nearby ({rankedRecs.length})
                </button>
              </div>

              {mobilePane === 'tuner' && rankedRecs[0] && (
                <div className="mobile-tuner-preview">
                  <div
                    className="song-meta"
                    style={{ flex: 1, cursor: 'pointer' }}
                    onClick={() => setMobilePane('nearby')}
                  >
                    <div style={{ fontSize: 10, color: '#38bdf8', fontFamily: 'var(--mono)' }}>
                      TOP MATCH · {Math.round(rankedRecs[0].score * 100)}% · {statusLabel}
                    </div>
                    <div className="song-title" style={{ fontSize: 12.5 }}>
                      {rankedRecs[0].song.title} — <span style={{ color: '#8b9bb8', fontWeight: 400 }}>{rankedRecs[0].song.artist}</span>
                    </div>
                  </div>
                  <button
                    className="btn sm primary"
                    onClick={() => playSongList(rankedRecs.map((r) => r.song), 0)}
                  >
                    <Play size={11} /> Play
                  </button>
                </div>
              )}

              <div className="explorer-grid" data-mobile-pane={mobilePane}>
              <LatentMap
                songs={songs}
                clusters={space.clusters}
                homePos={homePos}
                activePos={activePos}
                trail={trail}
                topRecs={rankedRecs}
                likedVideoIds={likedIds}
                currentVideoId={currentSong?.videoId ?? null}
                onTeleportMapPoint={(mx, my) => {
                  const vec = vectorFrom2DClick(mx, my, embeddingsRef.current, songs, dim);
                  moveVector(vec, `Map Jump (${mx.toFixed(2)}, ${my.toFixed(2)})`);
                }}
                onSelectSong={(song, play) => {
                  moveVector(getSongVector(embeddingsRef.current, song.id, dim), `Song: ${song.title}`);
                  if (play) playSongList([song, ...rankedRecs.slice(0, 25).map((r) => r.song)], 0);
                }}
                onTeleportCluster={(c: ClusterInfo) => {
                  moveVector(normalize(c.centroid), `Cluster: ${c.name}`);
                }}
              />

              <LatentControls
                activeVec={activeVec}
                homeVec={homeVec}
                tasteFacets={space.tasteFacets ?? []}
                pcaAxes={space.pcaAxes}
                conceptAxes={space.conceptAxes}
                clusters={space.clusters}
                archetypes={space.archetypes}
                songs={songs}
                bookmarks={bookmarks}
                currentSong={currentSong}
                canUndo={trail.length > 1}
                liveGravity={liveGravity}
                onPerturb={(eps) => moveVector(perturb(activeVec, eps), `Perturb ε=${eps.toFixed(2)}`)}
                onOrthogonalPerturb={(deg) =>
                  moveVector(orthogonalPerturb(activeVec, (deg * Math.PI) / 180), `Orthogonal Step ${deg}°`)
                }
                onRepelCurrent={(str) => {
                  if (!currentSong) return;
                  const sv = getSongVector(embeddingsRef.current, currentSong.id, dim);
                  moveVector(repel(activeVec, sv, str), `Pushed away from ${currentSong.title}`);
                }}
                onSteerAxis={(axisVec, delta, label) =>
                  moveVector(steerAlongAxis(activeVec, axisVec, delta), label)
                }
                onSteerConcept={(ax, dir, step) => {
                  if (dir === 1 && ax.centroid) {
                    moveVector(slerp(activeVec, ax.centroid, step), `+ ${ax.name}`);
                  } else if (dir === -1 && ax.centroid) {
                    moveVector(repel(activeVec, ax.centroid, step * 0.85), `− ${ax.name}`);
                  } else {
                    moveVector(steerAlongAxis(activeVec, ax.vector, dir * step), `${dir > 0 ? '+' : '−'} ${ax.name}`);
                  }
                }}
                onResetHome={() => moveVector(homeVec, 'Home Vector (Your YouTube Music Taste)')}
                onUndo={() => {
                  if (trail.length <= 1) return;
                  const nextTrail = trail.slice(0, -1);
                  const prevPt = nextTrail[nextTrail.length - 1];
                  setTrail(nextTrail);
                  setActiveVec(prevPt.vector);
                  setStatusLabel(prevPt.label);
                  scheduleCursorSync(prevPt.vector, liveGravity, discoverMode, prevPt.label);
                }}
                onToggleLiveGravity={() => {
                  const next = !liveGravity;
                  setLiveGravity(next);
                  scheduleCursorSync(activeVec, next, discoverMode, statusLabel);
                }}
                onTeleportAntipode={() => moveVector(antipode(homeVec), 'Antipode (−u_home)')}
                onTeleportRandom={() => moveVector(randomUnitVector(dim), 'Random Hypersphere Coordinate')}
                onTeleportCluster={(c) => moveVector(normalize(c.centroid), `Cluster: ${c.name}`)}
                onTeleportArchetype={(a: ArchetypeListener) =>
                  moveVector(normalize(a.vector), `Archetype: ${a.name}`)
                }
                onTeleportSong={(s) =>
                  moveVector(getSongVector(embeddingsRef.current, s.id, dim), `Song: ${s.title}`)
                }
                onTeleportArtist={(artist) => {
                  const vecs = songs
                    .filter((s) => s.artist === artist)
                    .map((s) => getSongVector(embeddingsRef.current, s.id, dim));
                  if (vecs.length > 0) moveVector(centroid(vecs), `Artist centroid: ${artist}`);
                }}
                onTeleportVector={(v, label) => moveVector(normalize(v), label)}
                onSlerpPreview={(targetVec, t, label) =>
                  moveVector(slerp(homeVec, targetVec, t), label, false)
                }
                onVectorAlchemy={(plusS, minusS, a) => {
                  const pVec = getSongVector(embeddingsRef.current, plusS.id, dim);
                  const mVec = getSongVector(embeddingsRef.current, minusS.id, dim);
                  moveVector(
                    vectorArithmetic(activeVec, pVec, mVec, a),
                    `Alchemy: +${plusS.title} − ${minusS.title}`,
                  );
                }}
                onSaveBookmark={handleSaveBookmark}
                onDeleteBookmark={handleDeleteBookmark}
              />

              <div className="pane">
                <div className="pane-header">
                  <div className="pane-title">
                    Recommended Nearby ({rankedRecs.length})
                  </div>
                  <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                    <button
                      className={`toggle-pill ${discoverMode !== 'all' ? 'on' : ''}`}
                      onClick={() => {
                        const next =
                          discoverMode === 'new_artists'
                            ? 'new_songs'
                            : discoverMode === 'new_songs'
                              ? 'all'
                              : 'new_artists';
                        setDiscoverMode(next);
                        scheduleCursorSync(activeVec, liveGravity, next, statusLabel);
                      }}
                      title="Cycle discovery filter: New Artists → New Songs → All Songs"
                    >
                      {discoverMode === 'new_artists'
                        ? 'New Artists'
                        : discoverMode === 'new_songs'
                          ? 'New Songs'
                          : 'All Songs'}
                    </button>
                    <button
                      className="btn sm primary"
                      onClick={() => playSongList(rankedRecs.map((r) => r.song), 0)}
                    >
                      <Play size={11} /> Play Radio
                    </button>
                  </div>
                </div>
                <div className="pane-body">
                  {rankedRecs.map((r, idx) =>
                    renderSongRow(
                      r.song,
                      rankedRecs.map((x) => x.song),
                      idx,
                      r.score,
                    ),
                  )}
                </div>
              </div>
            </div>
            </div>
          )}

          {nav === 'playlists' && (
            <div className="full-pane">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
                <div>
                  <h2 style={{ margin: 0, fontSize: 20 }}>Playlists</h2>
                  <div style={{ fontSize: 12.5, color: '#8b9bb8', marginTop: 3 }}>
                    Your imported YouTube Music playlists + custom DynamoDB playlists. Teleport to any playlist centroid in S²⁵⁵.
                  </div>
                </div>
                <div style={{ display: 'flex', gap: 8 }}>
                  <input
                    className="input"
                    style={{ width: 220 }}
                    placeholder="New playlist name..."
                    value={newPlaylistName}
                    onChange={(e) => setNewPlaylistName(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' && newPlaylistName.trim()) {
                        handleCreatePlaylist(newPlaylistName);
                      }
                    }}
                  />
                  <button
                    className="btn primary"
                    disabled={!newPlaylistName.trim()}
                    onClick={() => handleCreatePlaylist(newPlaylistName)}
                  >
                    <Plus size={14} /> Create
                  </button>
                </div>
              </div>

              {selectedPlaylistId ? (
                (() => {
                  const pl = allPlaylists.find((p) => p.id === selectedPlaylistId);
                  if (!pl) return null;
                  const tracks = pl.videoIds
                    .map((v) => songByVideoId.get(v))
                    .filter((x): x is Song => Boolean(x));
                  return (
                    <div style={{ marginTop: 18 }}>
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 14, flexWrap: 'wrap', gap: 10 }}>
                        <div>
                          <button className="btn sm" onClick={() => setSelectedPlaylistId(null)} style={{ marginBottom: 8 }}>
                            ← All Playlists
                          </button>
                          <h3 style={{ margin: 0 }}>{pl.name}</h3>
                          <div style={{ fontSize: 12, color: '#8b9bb8' }}>
                            {tracks.length} tracks · {pl.source === 'ytm' ? 'Imported from YouTube Music' : 'Custom synced playlist'}
                          </div>
                        </div>
                        <div style={{ display: 'flex', gap: 8 }}>
                          <button className="btn primary" onClick={() => playSongList(tracks, 0)} disabled={tracks.length === 0}>
                            <Play size={14} /> Play All
                          </button>
                          <button className="btn" onClick={() => handleTeleportPlaylist(pl)} disabled={tracks.length === 0}>
                            <Crosshair size={14} /> Teleport to Centroid
                          </button>
                          {pl.source === 'custom' && (
                            <button className="btn danger" onClick={() => handleDeletePlaylist(pl.id)}>
                              <Trash2 size={14} /> Delete
                            </button>
                          )}
                        </div>
                      </div>
                      <div>
                        {tracks.map((s, idx) =>
                          renderSongRow(
                            s,
                            tracks,
                            idx,
                            undefined,
                            pl.source === 'custom' ? (
                              <button
                                className="icon-btn"
                                title="Remove from playlist"
                                onClick={() => handleRemoveSongFromPlaylist(pl, s.videoId)}
                              >
                                <X size={14} />
                              </button>
                            ) : undefined,
                          ),
                        )}
                      </div>
                    </div>
                  );
                })()
              ) : (
                <div className="playlist-grid">
                  {allPlaylists.map((pl) => (
                    <div key={pl.id} className="playlist-card">
                      <div>
                        <div style={{ fontWeight: 700, fontSize: 15 }}>{pl.name}</div>
                        <div style={{ fontSize: 12, color: '#8b9bb8', marginTop: 3 }}>
                          {pl.videoIds.length} tracks · {pl.source === 'ytm' ? 'YouTube Music' : 'Custom'}
                        </div>
                      </div>
                      <div style={{ display: 'flex', gap: 6, marginTop: 'auto' }}>
                        <button className="btn sm primary" style={{ flex: 1 }} onClick={() => setSelectedPlaylistId(pl.id)}>
                          Open
                        </button>
                        <button className="btn sm" onClick={() => handleTeleportPlaylist(pl)} title="Teleport to playlist centroid">
                          <Crosshair size={12} /> Centroid
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {nav === 'liked' && (
            <div className="full-pane">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
                <div>
                  <h2 style={{ margin: 0, fontSize: 20 }}>Liked Songs ({likedSongsList.length})</h2>
                  <div style={{ fontSize: 12.5, color: '#8b9bb8', marginTop: 3 }}>
                    Your YouTube Music likes combined with tracks liked inside Latent Tuner.
                  </div>
                </div>
                <button
                  className="btn primary"
                  disabled={likedSongsList.length === 0}
                  onClick={() => playSongList(likedSongsList, 0)}
                >
                  <Play size={14} /> Play Liked
                </button>
              </div>
              {likedSongsList.map((s, idx) => renderSongRow(s, likedSongsList, idx))}
            </div>
          )}

          {nav === 'search' && (
            <div className="full-pane">
              <h2 style={{ margin: '0 0 10px', fontSize: 20 }}>Search Catalog ({songs.length.toLocaleString()} tracks)</h2>
              <input
                className="input"
                style={{ maxWidth: 460, marginBottom: 14 }}
                placeholder="Search by song title, artist, album, or genre tag..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
              />
              <div>
                {searchResults.map((s, idx) => renderSongRow(s, searchResults, idx))}
              </div>
            </div>
          )}
        </main>
      </div>

      <YouTubePlayerBar
        ref={playerBarRef}
        currentSong={currentSong}
        isLiked={currentSong ? likedIds.has(currentSong.videoId) : false}
        isDisliked={currentSong ? dislikedIds.has(currentSong.videoId) : false}
        shuffle={shuffle}
        repeat={repeat}
        liveGravity={liveGravity}
        onNext={handleNext}
        onPrev={handlePrev}
        onToggleShuffle={() => setShuffle((s) => !s)}
        onToggleRepeat={() => setRepeat((r) => !r)}
        onLike={handleLike}
        onDislike={handleDislike}
        onTeleportToSong={(s) => {
          moveVector(getSongVector(embeddingsRef.current, s.id, dim), `Song: ${s.title}`);
          setNav('explorer');
          setMobilePane('map');
        }}
        onAddToPlaylist={(s) => setPlaylistModalSong(s)}
      />

      <nav className="mobile-bottom-nav" aria-label="Primary navigation">
        <button
          className={`mobile-nav-item ${nav === 'explorer' ? 'active' : ''}`}
          onClick={() => setNav('explorer')}
        >
          <Sparkles size={18} />
          <span>Explore</span>
        </button>
        <button
          className={`mobile-nav-item ${nav === 'playlists' ? 'active' : ''}`}
          onClick={() => setNav('playlists')}
        >
          <ListMusic size={18} />
          <span>Playlists</span>
        </button>
        <button
          className={`mobile-nav-item ${nav === 'liked' ? 'active' : ''}`}
          onClick={() => setNav('liked')}
        >
          <Heart size={18} />
          <span>Liked</span>
        </button>
        <button
          className={`mobile-nav-item ${nav === 'search' ? 'active' : ''}`}
          onClick={() => setNav('search')}
        >
          <Search size={18} />
          <span>Search</span>
        </button>
      </nav>

      {playlistModalSong && (
        <div className="modal-backdrop" onClick={() => setPlaylistModalSong(null)}>
          <div className="modal-box" style={{ maxWidth: 420 }} onClick={(e) => e.stopPropagation()}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
              <h3 style={{ margin: 0, fontSize: 16 }}>Add to Playlist</h3>
              <button className="icon-btn" onClick={() => setPlaylistModalSong(null)}><X size={16} /></button>
            </div>
            <div style={{ fontSize: 12.5, color: '#8b9bb8', marginBottom: 12 }}>
              {playlistModalSong.title} — {playlistModalSong.artist}
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginBottom: 14 }}>
              {customPlaylists.map((pl) => (
                <button
                  key={pl.id}
                  className="btn"
                  style={{ justifyContent: 'space-between' }}
                  onClick={() => handleAddSongToPlaylist(pl, playlistModalSong)}
                >
                  <span>{pl.name}</span>
                  <span style={{ fontFamily: 'var(--mono)', fontSize: 11, color: '#8b9bb8' }}>
                    {pl.videoIds.length} tracks
                  </span>
                </button>
              ))}
            </div>
            <div style={{ display: 'flex', gap: 8 }}>
              <input
                className="input"
                placeholder="Or create new playlist..."
                value={newPlaylistName}
                onChange={(e) => setNewPlaylistName(e.target.value)}
              />
              <button
                className="btn primary"
                disabled={!newPlaylistName.trim()}
                onClick={async () => {
                  await handleCreatePlaylist(newPlaylistName, [playlistModalSong.videoId]);
                  setPlaylistModalSong(null);
                }}
              >
                Create & Add
              </button>
            </div>
          </div>
        </div>
      )}

      {showMetrics && (
        <div className="modal-backdrop" onClick={() => setShowMetrics(false)}>
          <div className="modal-box" onClick={(e) => e.stopPropagation()}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
              <h3 style={{ margin: 0, fontSize: 17 }}>256-D Two-Tower Embedder Metrics</h3>
              <button className="icon-btn" onClick={() => setShowMetrics(false)}><X size={16} /></button>
            </div>
            <div style={{ fontSize: 12.5, color: '#8b9bb8', lineHeight: 1.5 }}>
              Multimodal 256-D graph two-tower embedder ({space.metrics.version ?? 'v3'}) trained on your YouTube Music library,{' '}
              {(space.metrics.dataset.numCommunityCurators ?? 606).toLocaleString()} YT Music community playlists,{' '}
              {(space.metrics.dataset.numListenBrainzUsers ?? 22385).toLocaleString()} real 2026 ListenBrainz users, Last.fm 2K tags, BGE semantic text, and dual LAION-CLAP + MIT-AST audio on <strong>S²⁵⁵</strong>.
            </div>

            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: 12 }}>
              <span className="pill">Songs <strong>{(space.metrics.dataset.exportedCatalogSongs ?? space.metrics.dataset.numSongs)?.toLocaleString()}</strong></span>
              <span className="pill">Training Users <strong>{space.metrics.dataset.numTrainingUsers?.toLocaleString()}</strong></span>
              {space.metrics.dataset.directAudioSongs !== undefined && (
                <span className="pill">Direct Audio <strong>{space.metrics.dataset.directAudioSongs.toLocaleString()}</strong></span>
              )}
              <span className="pill">Effective Rank <strong>{space.metrics.geometry.effectiveRank}</strong></span>
              <span className="pill">Int8 Cos Err <strong>{space.metrics.geometry.int8QuantCosineError}</strong></span>
            </div>

            {space.metrics.evalNickUnseenArtist && (
              <>
                <h4 style={{ margin: '16px 0 6px', fontSize: 13 }}>
                  Strict Unseen-Artist Holdout (25% Entire Artists Held Out)
                </h4>
                <table className="metrics-table">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>Recall@20</th>
                      <th>Recall@50</th>
                      <th>NDCG@20</th>
                      <th>MRR</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(space.metrics.evalNickUnseenArtist).map(([name, m]) => {
                      const isWinner = name === space.metrics.winner || name.includes('256d');
                      return (
                        <tr key={name}>
                          <td style={{ fontFamily: 'var(--sans)', fontWeight: isWinner ? 700 : 400 }}>
                            {name}
                          </td>
                          <td>{(m.recall20 * 100).toFixed(1)}%</td>
                          <td>{(m.recall50 * 100).toFixed(1)}%</td>
                          <td>{m.ndcg20.toFixed(3)}</td>
                          <td>{m.mrr.toFixed(3)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </>
            )}

            <h4 style={{ margin: '16px 0 6px', fontSize: 13 }}>Held-Out Track Evaluation (Your Library)</h4>
            <table className="metrics-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Recall@20</th>
                  <th>Recall@50</th>
                  <th>NDCG@20</th>
                  <th>MRR</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(space.metrics.evalNickHeldOut).map(([name, m]) => {
                  const isWinner = name === space.metrics.winner || name.includes('256d');
                  return (
                    <tr key={name}>
                      <td style={{ fontFamily: 'var(--sans)', fontWeight: isWinner ? 700 : 400 }}>
                        {name}
                      </td>
                      <td>{(m.recall20 * 100).toFixed(1)}%</td>
                      <td>{(m.recall50 * 100).toFixed(1)}%</td>
                      <td>{m.ndcg20.toFixed(3)}</td>
                      <td>{m.mrr.toFixed(3)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>

            <h4 style={{ margin: '16px 0 6px', fontSize: 13 }}>Multi-User Held-Out Cohort Evaluation</h4>
            <table className="metrics-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Recall@20</th>
                  <th>Recall@50</th>
                  <th>NDCG@20</th>
                  <th>MRR</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(space.metrics.evalMultiUserCohort).map(([name, m]) => {
                  const isWinner = name === space.metrics.winner || name.includes('256d');
                  return (
                    <tr key={name}>
                      <td style={{ fontFamily: 'var(--sans)', fontWeight: isWinner ? 700 : 400 }}>
                        {name}
                      </td>
                      <td>{(m.recall20 * 100).toFixed(1)}%</td>
                      <td>{(m.recall50 * 100).toFixed(1)}%</td>
                      <td>{m.ndcg20.toFixed(3)}</td>
                      <td>{m.mrr.toFixed(3)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>

            {space.metrics.evalSteeringCalibration && (
              <>
                <h4 style={{ margin: '16px 0 6px', fontSize: 13 }}>Steering Calibration (Target Concept Purity@10 from Home)</h4>
                <table className="metrics-table">
                  <thead>
                    <tr>
                      <th>Concept</th>
                      <th>At 45% Geodesic</th>
                      <th>At 70% Geodesic</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(space.metrics.evalSteeringCalibration).map(([k, v]) => (
                      <tr key={k}>
                        <td style={{ fontFamily: 'var(--sans)' }}>{k}</td>
                        <td>{Math.round(v.purity10_at_45pct * 100)}%</td>
                        <td>{Math.round(v.purity10_at_70pct * 100)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </>
            )}

            {space.metrics.evalAudioSteeringCalibration &&
              Object.keys(space.metrics.evalAudioSteeringCalibration).length > 0 && (
                <>
                  <h4 style={{ margin: '16px 0 6px', fontSize: 13 }}>
                    Audio Sonic Steering Calibration (AudioSet AST Z-Score Shift at 55% Geodesic)
                  </h4>
                  <table className="metrics-table">
                    <thead>
                      <tr>
                        <th>Sonic Axis</th>
                        <th>Home Z</th>
                        <th>Steered 55% Z</th>
                        <th>Probe AUC</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(space.metrics.evalAudioSteeringCalibration).map(([k, v]) => (
                        <tr key={k}>
                          <td style={{ fontFamily: 'var(--sans)' }}>{k.replace(/^sonic_/, '')}</td>
                          <td>{v.homeMeanZ >= 0 ? `+${v.homeMeanZ.toFixed(2)}` : v.homeMeanZ.toFixed(2)}</td>
                          <td>
                            {v.steered55MeanZ >= 0 ? `+${v.steered55MeanZ.toFixed(2)}` : v.steered55MeanZ.toFixed(2)}
                          </td>
                          <td>{v.auc.toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </>
              )}
          </div>
        </div>
      )}
    </div>
  );
};
