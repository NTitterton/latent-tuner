import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import {
  Crosshair,
  Heart,
  ListPlus,
  Pause,
  Play,
  Repeat,
  Shuffle,
  SkipBack,
  SkipForward,
  ThumbsDown,
  Tv,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import type { Song } from '../types';

declare global {
  interface Window {
    YT?: {
      Player: new (
        el: HTMLElement | string,
        opts: {
          width?: string | number;
          height?: string | number;
          videoId?: string;
          playerVars?: Record<string, string | number>;
          events?: {
            onReady?: () => void;
            onStateChange?: (e: { data: number }) => void;
            onError?: (e: { data: number }) => void;
          };
        },
      ) => YTPlayerInstance;
      PlayerState: { ENDED: number; PLAYING: number; PAUSED: number; BUFFERING: number; CUED: number };
    };
    onYouTubeIframeAPIReady?: () => void;
  }
}

interface YTPlayerInstance {
  loadVideoById(videoId: string): void;
  playVideo(): void;
  pauseVideo(): void;
  seekTo(seconds: number, allowSeekAhead: boolean): void;
  setVolume(vol: number): void;
  getCurrentTime(): number;
  getDuration(): number;
  getPlayerState(): number;
  destroy(): void;
}

export interface YouTubePlayerHandle {
  /** Call synchronously inside user click/tap handlers to preserve iOS/mobile audio gesture. */
  loadAndPlayNow: (videoId: string) => void;
}

interface YouTubePlayerBarProps {
  currentSong: Song | null;
  isLiked: boolean;
  isDisliked: boolean;
  shuffle: boolean;
  repeat: boolean;
  liveGravity: boolean;
  onNext: () => void;
  onPrev: () => void;
  onToggleShuffle: () => void;
  onToggleRepeat: () => void;
  onLike: (song: Song) => void;
  onDislike: (song: Song) => void;
  onTeleportToSong: (song: Song) => void;
  onAddToPlaylist: (song: Song) => void;
}

function fmtTime(sec: number): string {
  if (!Number.isFinite(sec) || sec <= 0) return '0:00';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s < 10 ? '0' : ''}${s}`;
}

export const YouTubePlayerBar = forwardRef<YouTubePlayerHandle, YouTubePlayerBarProps>(
  (
    {
      currentSong,
      isLiked,
      isDisliked,
      shuffle,
      repeat,
      liveGravity,
      onNext,
      onPrev,
      onToggleShuffle,
      onToggleRepeat,
      onLike,
      onDislike,
      onTeleportToSong,
      onAddToPlaylist,
    },
    ref,
  ) => {
    const playerRef = useRef<YTPlayerInstance | null>(null);
    const readyRef = useRef(false);
    const pendingVidRef = useRef<string | null>(null);
    const lastLoadedVidRef = useRef<string | null>(null);
    const repeatRef = useRef(repeat);
    const onNextRef = useRef(onNext);
    const unlockTimerRef = useRef<number | null>(null);
    const audioUnlockedRef = useRef(false);
    const consecutiveErrorsRef = useRef(0);

    const [isPlaying, setIsPlaying] = useState(false);
    const [isBuffering, setIsBuffering] = useState(false);
    const [needsManualUnlock, setNeedsManualUnlock] = useState(false);
    const [playbackNotice, setPlaybackNotice] = useState<string | null>(null);
    const [curTime, setCurTime] = useState(0);
    const [duration, setDuration] = useState(0);
    const [volume, setVolume] = useState(85);
    const [muted, setMuted] = useState(false);
    const [showVideo, setShowVideo] = useState(false);
    const [sheetOpen, setSheetOpen] = useState(false);

    repeatRef.current = repeat;
    onNextRef.current = onNext;

    const armUnlockWatchdog = () => {
      if (unlockTimerRef.current) window.clearTimeout(unlockTimerRef.current);
      // If iOS Safari blocks programmatic autoplay inside the cross-origin iframe,
      // reveal the YouTube player frame so the user can tap Play inside it once to unlock audio.
      unlockTimerRef.current = window.setTimeout(() => {
        if (!playerRef.current || !readyRef.current) return;
        try {
          const st = playerRef.current.getPlayerState();
          // 1 = PLAYING, 3 = BUFFERING
          if (st !== 1 && st !== 3) {
            setShowVideo(true);
            setNeedsManualUnlock(true);
          }
        } catch {
          // ignore
        }
      }, 1700);
    };

    const loadAndPlayImmediate = (videoId: string) => {
      setCurTime(0);
      setIsBuffering(true);
      setNeedsManualUnlock(false);
      setPlaybackNotice(null);
      lastLoadedVidRef.current = videoId;
      if (readyRef.current && playerRef.current) {
        try {
          playerRef.current.loadVideoById(videoId);
          playerRef.current.playVideo();
          armUnlockWatchdog();
        } catch {
          // ignore
        }
      } else {
        pendingVidRef.current = videoId;
      }
    };

    useImperativeHandle(ref, () => ({
      loadAndPlayNow: loadAndPlayImmediate,
    }));

    useEffect(() => {
      const initPlayer = () => {
        if (!window.YT?.Player || playerRef.current) return;
        playerRef.current = new window.YT.Player('yt-iframe-host', {
          width: '100%',
          height: '100%',
          playerVars: {
            autoplay: 1,
            controls: 1,
            enablejsapi: 1,
            modestbranding: 1,
            rel: 0,
            playsinline: 1,
            origin: window.location.origin,
          },
          events: {
            onReady: () => {
              readyRef.current = true;
              try {
                playerRef.current?.setVolume(volume);
              } catch {
                // ignore on iOS where volume is hardware-controlled
              }
              if (pendingVidRef.current) {
                const vid = pendingVidRef.current;
                pendingVidRef.current = null;
                lastLoadedVidRef.current = vid;
                playerRef.current?.loadVideoById(vid);
                playerRef.current?.playVideo();
                armUnlockWatchdog();
              }
            },
            onStateChange: (ev) => {
              // -1 unstarted, 0 ended, 1 playing, 2 paused, 3 buffering, 5 cued
              if (ev.data === 1) {
                audioUnlockedRef.current = true;
                consecutiveErrorsRef.current = 0;
                setIsPlaying(true);
                setIsBuffering(false);
                setNeedsManualUnlock(false);
                setPlaybackNotice(null);
                if (unlockTimerRef.current) window.clearTimeout(unlockTimerRef.current);
              } else if (ev.data === 3) {
                setIsBuffering(true);
              } else if (ev.data === 2) {
                setIsPlaying(false);
                setIsBuffering(false);
              } else if (ev.data === 5 || ev.data === -1) {
                setIsPlaying(false);
                setIsBuffering(false);
              } else if (ev.data === 0) {
                setIsPlaying(false);
                setIsBuffering(false);
                if (repeatRef.current) {
                  playerRef.current?.seekTo(0, true);
                  playerRef.current?.playVideo();
                } else {
                  onNextRef.current();
                }
              }
            },
            onError: () => {
              setIsPlaying(false);
              setIsBuffering(false);
              consecutiveErrorsRef.current += 1;
              if (consecutiveErrorsRef.current <= 3) {
                window.setTimeout(() => onNextRef.current(), 350);
              } else {
                setPlaybackNotice('Track unavailable — tap Next or pick another song');
              }
            },
          },
        });
      };

      if (window.YT?.Player) {
        initPlayer();
      } else {
        window.onYouTubeIframeAPIReady = initPlayer;
        if (!document.querySelector('script[src="https://www.youtube.com/iframe_api"]')) {
          const tag = document.createElement('script');
          tag.src = 'https://www.youtube.com/iframe_api';
          document.head.appendChild(tag);
        }
      }

      const timer = window.setInterval(() => {
        if (!playerRef.current || !readyRef.current) return;
        try {
          const ct = playerRef.current.getCurrentTime();
          const dur = playerRef.current.getDuration();
          if (Number.isFinite(ct)) setCurTime(ct);
          if (Number.isFinite(dur) && dur > 0) setDuration(dur);
        } catch {
          // ignore
        }
      }, 500);

      return () => {
        window.clearInterval(timer);
        if (unlockTimerRef.current) window.clearTimeout(unlockTimerRef.current);
      };
    }, []);

    // Fallback load when currentSong changes asynchronously (e.g. auto-advance after track end)
    useEffect(() => {
      if (!currentSong) return;
      setDuration(currentSong.durationSec || 0);
      if (lastLoadedVidRef.current === currentSong.videoId) return;
      loadAndPlayImmediate(currentSong.videoId);
    }, [currentSong?.videoId]);

    const togglePlay = () => {
      if (!currentSong) {
        onNext();
        return;
      }
      if (!playerRef.current || !readyRef.current) {
        pendingVidRef.current = currentSong.videoId;
        setShowVideo(true);
        return;
      }
      if (isPlaying) {
        playerRef.current.pauseVideo();
      } else {
        setIsBuffering(true);
        if (lastLoadedVidRef.current !== currentSong.videoId) {
          lastLoadedVidRef.current = currentSong.videoId;
          playerRef.current.loadVideoById(currentSong.videoId);
        }
        playerRef.current.playVideo();
        armUnlockWatchdog();
      }
    };

    const handleSeek = (val: number) => {
      setCurTime(val);
      playerRef.current?.seekTo(val, true);
    };

    const handleVolume = (val: number) => {
      setVolume(val);
      setMuted(val === 0);
      playerRef.current?.setVolume(val);
    };

    const toggleMute = () => {
      if (muted) {
        setMuted(false);
        playerRef.current?.setVolume(volume || 75);
      } else {
        setMuted(true);
        playerRef.current?.setVolume(0);
      }
    };

    return (
      <>
        <div className={`yt-pip ${showVideo ? '' : 'minimized'}`}>
          {showVideo && (
            <div className="yt-pip-bar">
              <span>
                {needsManualUnlock
                  ? 'Tap ▶ in YouTube once to enable mobile audio'
                  : 'YouTube Player'}
              </span>
              <button
                className="icon-btn"
                style={{ width: 22, height: 22 }}
                title="Hide video"
                onClick={() => {
                  setShowVideo(false);
                  setNeedsManualUnlock(false);
                }}
              >
                <X size={13} />
              </button>
            </div>
          )}
          <div className="yt-iframe-wrap">
            <div id="yt-iframe-host" style={{ width: '100%', height: '100%' }} />
          </div>
        </div>

        <footer className="player-bar">
          <div className="player-now">
            {currentSong ? (
              <>
                <img
                  className="player-art"
                  src={currentSong.thumb}
                  alt={currentSong.title}
                  referrerPolicy="no-referrer"
                />
                <div className="song-meta">
                  <div className="song-title">{currentSong.title}</div>
                  <div className="song-artist">{currentSong.artist}</div>
                </div>
                <button
                  className={`icon-btn ${isLiked ? 'liked' : ''}`}
                  title={liveGravity ? 'Like (pulls latent cursor toward song)' : 'Like'}
                  onClick={() => onLike(currentSong)}
                >
                  <Heart size={16} fill={isLiked ? 'currentColor' : 'none'} />
                </button>
                <button
                  className={`icon-btn ${isDisliked ? 'disliked' : ''}`}
                  title={liveGravity ? 'Dislike (pushes latent cursor away)' : 'Dislike'}
                  onClick={() => onDislike(currentSong)}
                >
                  <ThumbsDown size={15} />
                </button>
              </>
            ) : (
              <div style={{ color: '#5d6d89', fontSize: 12.5 }}>
                Pick any track or explore latent space to start playing
              </div>
            )}
          </div>

          <div className="player-center">
            <div className="player-controls">
              <button
                className="icon-btn"
                style={{ color: shuffle ? '#38bdf8' : undefined }}
                title="Shuffle"
                onClick={onToggleShuffle}
              >
                <Shuffle size={15} />
              </button>
              <button className="icon-btn" title="Previous" onClick={onPrev}>
                <SkipBack size={18} />
              </button>
              <button className="play-circle" title={isPlaying ? 'Pause' : 'Play'} onClick={togglePlay}>
                {isPlaying ? <Pause size={18} /> : <Play size={18} style={{ marginLeft: 2 }} />}
              </button>
              <button className="icon-btn" title="Next" onClick={onNext}>
                <SkipForward size={18} />
              </button>
              <button
                className="icon-btn"
                style={{ color: repeat ? '#38bdf8' : undefined }}
                title="Repeat track"
                onClick={onToggleRepeat}
              >
                <Repeat size={15} />
              </button>
            </div>
            <div className="progress-row">
              <span>{fmtTime(curTime)}</span>
              <input
                type="range"
                min={0}
                max={Math.max(duration, 1)}
                step={1}
                value={Math.min(curTime, Math.max(duration, 1))}
                onChange={(e) => handleSeek(Number(e.target.value))}
              />
              <span>{fmtTime(duration)}</span>
            </div>
          </div>

          <div className="player-right">
            {currentSong && (
              <>
                <button
                  className="icon-btn"
                  title="Teleport cursor to this song"
                  onClick={() => onTeleportToSong(currentSong)}
                >
                  <Crosshair size={16} />
                </button>
                <button
                  className="icon-btn"
                  title="Add to playlist"
                  onClick={() => onAddToPlaylist(currentSong)}
                >
                  <ListPlus size={16} />
                </button>
              </>
            )}
            <button
              className="icon-btn"
              style={{ color: showVideo ? '#38bdf8' : undefined }}
              title={showVideo ? 'Hide YouTube video' : 'Show YouTube video'}
              onClick={() => setShowVideo((s) => !s)}
            >
              <Tv size={16} />
            </button>
            <button className="icon-btn" onClick={toggleMute} title="Mute / Unmute">
              {muted ? <VolumeX size={16} /> : <Volume2 size={16} />}
            </button>
            <input
              type="range"
              min={0}
              max={100}
              value={muted ? 0 : volume}
              onChange={(e) => handleVolume(Number(e.target.value))}
              style={{ width: 82 }}
            />
          </div>
        </footer>

        {/* Mobile Compact Mini-Player */}
        <div className="mobile-player-bar">
          <div className="mobile-progress-track">
            <div
              className="mobile-progress-fill"
              style={{ width: `${duration > 0 ? Math.min(100, (curTime / duration) * 100) : 0}%` }}
            />
          </div>
          <div className="mobile-player-row">
            {currentSong ? (
              <>
                <img
                  className="mobile-player-art"
                  src={currentSong.thumb}
                  alt={currentSong.title}
                  referrerPolicy="no-referrer"
                  onClick={() => setSheetOpen(true)}
                />
                <div className="song-meta" style={{ flex: 1 }} onClick={() => setSheetOpen(true)}>
                  <div className="song-title" style={{ fontSize: 12.5 }}>{currentSong.title}</div>
                  <div className="song-artist" style={{ fontSize: 11 }}>
                    {playbackNotice
                      ? playbackNotice
                      : needsManualUnlock
                        ? 'Tap ▶ in video box above to start audio'
                        : isBuffering && !isPlaying
                          ? 'Loading audio…'
                          : currentSong.artist}
                  </div>
                </div>
                <button
                  className={`icon-btn ${isLiked ? 'liked' : ''}`}
                  title="Like"
                  onClick={() => onLike(currentSong)}
                >
                  <Heart size={16} fill={isLiked ? 'currentColor' : 'none'} />
                </button>
                <button
                  className="icon-btn"
                  style={{ color: showVideo ? '#38bdf8' : undefined }}
                  title="Show YouTube Player"
                  onClick={() => setShowVideo((s) => !s)}
                >
                  <Tv size={16} />
                </button>
                <button className="play-circle" style={{ width: 34, height: 34 }} onClick={togglePlay}>
                  {isPlaying ? <Pause size={16} /> : <Play size={16} style={{ marginLeft: 2 }} />}
                </button>
                <button className="icon-btn" title="Next" onClick={onNext}>
                  <SkipForward size={17} />
                </button>
              </>
            ) : (
              <>
                <div style={{ flex: 1, fontSize: 12, color: '#8b9bb8' }}>
                  Tap any track or Play Radio to listen
                </div>
                <button className="play-circle" style={{ width: 34, height: 34 }} onClick={onNext}>
                  <Play size={16} style={{ marginLeft: 2 }} />
                </button>
              </>
            )}
          </div>
        </div>

        {/* Expandable Mobile Now-Playing Sheet */}
        {sheetOpen && currentSong && (
          <div className="modal-backdrop" onClick={() => setSheetOpen(false)}>
            <div className="mobile-player-sheet" onClick={(e) => e.stopPropagation()}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                <img
                  className="player-art"
                  src={currentSong.thumb}
                  alt={currentSong.title}
                  referrerPolicy="no-referrer"
                />
                <div className="song-meta" style={{ flex: 1 }}>
                  <div className="song-title" style={{ fontSize: 15 }}>{currentSong.title}</div>
                  <div className="song-artist" style={{ fontSize: 12.5 }}>{currentSong.artist}</div>
                </div>
                <button className="btn sm" onClick={() => setSheetOpen(false)}>Done</button>
              </div>

              <div className="progress-row" style={{ maxWidth: '100%' }}>
                <span>{fmtTime(curTime)}</span>
                <input
                  type="range"
                  min={0}
                  max={Math.max(duration, 1)}
                  step={1}
                  value={Math.min(curTime, Math.max(duration, 1))}
                  onChange={(e) => handleSeek(Number(e.target.value))}
                />
                <span>{fmtTime(duration)}</span>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-around', alignItems: 'center' }}>
                <button
                  className="icon-btn"
                  style={{ color: shuffle ? '#38bdf8' : undefined }}
                  onClick={onToggleShuffle}
                >
                  <Shuffle size={18} />
                </button>
                <button className="icon-btn" onClick={onPrev}>
                  <SkipBack size={22} />
                </button>
                <button className="play-circle" style={{ width: 48, height: 48 }} onClick={togglePlay}>
                  {isPlaying ? <Pause size={22} /> : <Play size={22} style={{ marginLeft: 2 }} />}
                </button>
                <button className="icon-btn" onClick={onNext}>
                  <SkipForward size={22} />
                </button>
                <button
                  className="icon-btn"
                  style={{ color: repeat ? '#38bdf8' : undefined }}
                  onClick={onToggleRepeat}
                >
                  <Repeat size={18} />
                </button>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 8 }}>
                <button className="btn sm" onClick={() => onLike(currentSong)}>
                  <Heart size={13} fill={isLiked ? '#f472b6' : 'none'} color={isLiked ? '#f472b6' : undefined} /> Like
                </button>
                <button className="btn sm" onClick={() => onDislike(currentSong)}>
                  <ThumbsDown size={13} color={isDisliked ? '#fb7185' : undefined} /> Skip
                </button>
                <button
                  className="btn sm"
                  onClick={() => {
                    onTeleportToSong(currentSong);
                    setSheetOpen(false);
                  }}
                >
                  <Crosshair size={13} /> Jump
                </button>
                <button
                  className="btn sm"
                  onClick={() => {
                    setSheetOpen(false);
                    onAddToPlaylist(currentSong);
                  }}
                >
                  <ListPlus size={13} /> List
                </button>
              </div>

              <button className="btn sm" onClick={() => setShowVideo((v) => !v)}>
                <Tv size={13} /> {showVideo ? 'Hide YouTube Video' : 'Show YouTube Video'}
              </button>
            </div>
          </div>
        )}
      </>
    );
  },
);

YouTubePlayerBar.displayName = 'YouTubePlayerBar';
