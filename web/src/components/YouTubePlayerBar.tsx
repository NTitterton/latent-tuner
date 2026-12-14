import React, { useEffect, useRef, useState } from 'react';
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
} from 'lucide-react';
import type { Song } from '../types';

declare global {
  interface Window {
    YT?: {
      Player: new (
        el: HTMLElement | string,
        opts: {
          videoId?: string;
          playerVars?: Record<string, string | number>;
          events?: {
            onReady?: () => void;
            onStateChange?: (e: { data: number }) => void;
            onError?: (e: { data: number }) => void;
          };
        },
      ) => YTPlayerInstance;
      PlayerState: { ENDED: number; PLAYING: number; PAUSED: number };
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
  destroy(): void;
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

export const YouTubePlayerBar: React.FC<YouTubePlayerBarProps> = ({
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
}) => {
  const playerRef = useRef<YTPlayerInstance | null>(null);
  const readyRef = useRef(false);
  const pendingVidRef = useRef<string | null>(null);
  const repeatRef = useRef(repeat);
  const onNextRef = useRef(onNext);

  const [isPlaying, setIsPlaying] = useState(false);
  const [curTime, setCurTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [volume, setVolume] = useState(80);
  const [muted, setMuted] = useState(false);
  const [showVideo, setShowVideo] = useState(false);

  repeatRef.current = repeat;
  onNextRef.current = onNext;

  useEffect(() => {
    const initPlayer = () => {
      if (!window.YT?.Player || playerRef.current) return;
      playerRef.current = new window.YT.Player('yt-iframe-host', {
        playerVars: {
          autoplay: 1,
          controls: 1,
          modestbranding: 1,
          rel: 0,
          playsinline: 1,
        },
        events: {
          onReady: () => {
            readyRef.current = true;
            playerRef.current?.setVolume(volume);
            if (pendingVidRef.current) {
              playerRef.current?.loadVideoById(pendingVidRef.current);
              pendingVidRef.current = null;
            }
          },
          onStateChange: (ev) => {
            if (ev.data === 1) setIsPlaying(true);
            else if (ev.data === 2) setIsPlaying(false);
            else if (ev.data === 0) {
              setIsPlaying(false);
              if (repeatRef.current) {
                playerRef.current?.seekTo(0, true);
                playerRef.current?.playVideo();
              } else {
                onNextRef.current();
              }
            }
          },
          onError: () => {
            // Skip unplayable/region-blocked embeds automatically
            onNextRef.current();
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
        // ignore player not ready
      }
    }, 500);

    return () => {
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    if (!currentSong) return;
    setCurTime(0);
    setDuration(currentSong.durationSec || 0);
    if (readyRef.current && playerRef.current) {
      playerRef.current.loadVideoById(currentSong.videoId);
      setIsPlaying(true);
    } else {
      pendingVidRef.current = currentSong.videoId;
    }
  }, [currentSong?.videoId]);

  const togglePlay = () => {
    if (!playerRef.current || !readyRef.current || !currentSong) return;
    if (isPlaying) playerRef.current.pauseVideo();
    else playerRef.current.playVideo();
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
        <div id="yt-iframe-host" style={{ width: '100%', height: '100%' }} />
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
    </>
  );
};
