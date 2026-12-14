import type { CustomPlaylist, LatentBookmark } from '../types';

export type DiscoverMode = 'new_artists' | 'new_songs' | 'all';

export interface RemoteUserState {
  userId: string;
  likes: string[];
  dislikes: string[];
  unliked?: string[];
  playlists: CustomPlaylist[];
  bookmarks: LatentBookmark[];
  cursor: {
    activeVector?: number[] | null;
    liveGravity: boolean;
    discoverOnly: boolean;
    discoverMode?: DiscoverMode | null;
    statusLabel?: string | null;
    updatedAt?: number;
  } | null;
}

const LOCAL_KEY = 'latent_tuner_state_v1';

function loadLocalFallback(): RemoteUserState {
  try {
    const raw = localStorage.getItem(LOCAL_KEY);
    if (raw) return JSON.parse(raw) as RemoteUserState;
  } catch {
    // ignore storage errors
  }
  return {
    userId: 'nick',
    likes: [],
    dislikes: [],
    playlists: [],
    bookmarks: [],
    cursor: null,
  };
}

export function saveLocalFallback(state: RemoteUserState): void {
  try {
    localStorage.setItem(LOCAL_KEY, JSON.stringify(state));
  } catch {
    // ignore storage quota errors
  }
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T | null> {
  try {
    const resp = await fetch(path, {
      ...init,
      headers: {
        'content-type': 'application/json',
        ...(init?.headers ?? {}),
      },
    });
    if (!resp.ok) return null;
    return (await resp.json()) as T;
  } catch {
    return null;
  }
}

export async function fetchUserState(): Promise<{ state: RemoteUserState; synced: boolean }> {
  const remote = await apiFetch<RemoteUserState>('/api/state');
  if (remote && Array.isArray(remote.likes)) {
    saveLocalFallback(remote);
    return { state: remote, synced: true };
  }
  return { state: loadLocalFallback(), synced: false };
}

export async function syncFeedback(
  videoId: string,
  status: 'like' | 'dislike' | 'unliked' | 'none',
): Promise<boolean> {
  const res = await apiFetch<{ ok: boolean }>(`/api/feedback/${encodeURIComponent(videoId)}`, {
    method: 'PUT',
    body: JSON.stringify({ status }),
  });
  return Boolean(res?.ok);
}

export async function syncCursor(payload: {
  activeVector: number[];
  liveGravity: boolean;
  discoverOnly: boolean;
  discoverMode: DiscoverMode;
  statusLabel: string;
}): Promise<boolean> {
  const res = await apiFetch<{ ok: boolean }>('/api/state/cursor', {
    method: 'PUT',
    body: JSON.stringify(payload),
  });
  return Boolean(res?.ok);
}

export async function apiCreatePlaylist(
  name: string,
  videoIds: string[],
  description = '',
): Promise<CustomPlaylist | null> {
  const res = await apiFetch<{ playlist: CustomPlaylist }>('/api/playlists', {
    method: 'POST',
    body: JSON.stringify({ name, description, videoIds }),
  });
  return res?.playlist ?? null;
}

export async function apiUpdatePlaylist(playlist: CustomPlaylist): Promise<CustomPlaylist | null> {
  const res = await apiFetch<{ playlist: CustomPlaylist }>(
    `/api/playlists/${encodeURIComponent(playlist.id)}`,
    {
      method: 'PUT',
      body: JSON.stringify(playlist),
    },
  );
  return res?.playlist ?? null;
}

export async function apiDeletePlaylist(id: string): Promise<boolean> {
  const res = await apiFetch<{ ok: boolean }>(`/api/playlists/${encodeURIComponent(id)}`, {
    method: 'DELETE',
  });
  return Boolean(res?.ok);
}

export async function apiCreateBookmark(payload: {
  name: string;
  note: string;
  vector: number[];
  x: number;
  y: number;
}): Promise<LatentBookmark | null> {
  const res = await apiFetch<{ bookmark: LatentBookmark }>('/api/bookmarks', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
  return res?.bookmark ?? null;
}

export async function apiDeleteBookmark(id: string): Promise<boolean> {
  const res = await apiFetch<{ ok: boolean }>(`/api/bookmarks/${encodeURIComponent(id)}`, {
    method: 'DELETE',
  });
  return Boolean(res?.ok);
}
