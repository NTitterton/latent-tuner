export interface Song {
  id: number;
  videoId: string;
  title: string;
  artist: string;
  album: string;
  durationSec: number;
  year: number | null;
  thumb: string;
  tags: string[];
  cluster: number;
  x: number;
  y: number;
  inLibrary: boolean;
  isLiked: boolean;
}

export interface PcaPole {
  label: string;
  tags: string[];
  artists: string[];
}

export interface PcaAxis {
  id: string;
  name: string;
  variance: number;
  pos: PcaPole;
  neg: PcaPole;
  vector: number[];
}

export interface ConceptAxis {
  id: string;
  name: string;
  auc: number;
  count: number;
  examples: string[];
  vector: number[];
}

export interface ClusterInfo {
  id: number;
  name: string;
  color: string;
  count: number;
  topTags: string[];
  topArtists: string[];
  centroid: number[];
}

export interface ArchetypeListener {
  id: string;
  name: string;
  cohortSize: number;
  topArtists: string[];
  vector: number[];
}

export interface ImportedPlaylist {
  id: string;
  name: string;
  description: string;
  songIds: number[];
  source: 'ytm';
}

export interface CustomPlaylist {
  id: string;
  name: string;
  description: string;
  videoIds: string[];
  source: 'custom' | 'ytm';
  createdAt: number;
  updatedAt: number;
}

export interface LatentBookmark {
  id: string;
  name: string;
  note: string;
  vector: number[];
  x: number;
  y: number;
  createdAt: number;
}

export interface EvalMetrics {
  recall20: number;
  recall50: number;
  ndcg20: number;
  mrr: number;
}

export interface SpaceData {
  dim: number;
  homeVector: number[];
  pcaAxes: PcaAxis[];
  conceptAxes: ConceptAxis[];
  clusters: ClusterInfo[];
  archetypes: ArchetypeListener[];
  importedPlaylists: ImportedPlaylist[];
  metrics: {
    dim: number;
    epochs: number;
    device: string;
    dataset: Record<string, number>;
    geometry: Record<string, number>;
    evalNickHeldOut: Record<string, EvalMetrics>;
    evalMultiUserCohort: Record<string, EvalMetrics>;
  };
}

export interface TrailPoint {
  x: number;
  y: number;
  label: string;
  vector: Float32Array;
}

export interface RankedSong {
  song: Song;
  score: number;
  homeScore: number;
}
