import Constants from 'expo-constants';
import { Platform } from 'react-native';

export const API_BASE_URL: string =
  process.env.EXPO_PUBLIC_API_BASE_URL ||
  (Constants.expoConfig?.extra as any)?.apiBaseUrl ||
  'http://localhost:8000';

export type Verdict = {
  ai_probability: number;
  label: string;
  confidence: 'low' | 'medium' | 'high';
};

export type AnalyzeResponse = {
  kind: 'image' | 'pdf';
  filename: string;
  size_bytes: number;
  verdict: Verdict;
  metadata_analysis: any;
  model_analysis?: any;
  pages_analyzed?: number;
  page_results?: any[];
  note?: string | null;
};

async function uriToBlob(uri: string): Promise<Blob> {
  // Works for blob:, data:, file: (when fetched in browser) and http(s) URIs.
  const res = await fetch(uri);
  return await res.blob();
}

export async function analyzeFile(
  uri: string,
  name: string,
  mimeType: string,
  webFile?: File | Blob | null,
): Promise<AnalyzeResponse> {
  const form = new FormData();

  if (Platform.OS === 'web') {
    // On web, we need a real Blob/File. expo-document-picker provides `file`
    // on web; for image-picker we fetch the blob URI.
    let blob: Blob;
    if (webFile) {
      blob = webFile;
    } else {
      blob = await uriToBlob(uri);
    }
    // Wrap as File to ensure filename + content-type round-trip cleanly
    const file =
      typeof File !== 'undefined' && !(blob instanceof File)
        ? new File([blob], name, { type: mimeType || blob.type || 'application/octet-stream' })
        : (blob as File);
    form.append('file', file, name);
  } else {
    // React Native (iOS/Android) FormData file shape
    // @ts-expect-error: RN-only file descriptor
    form.append('file', { uri, name, type: mimeType });
  }

  const res = await fetch(`${API_BASE_URL}/analyze`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Server ${res.status}: ${text}`);
  }
  return (await res.json()) as AnalyzeResponse;
}

export async function ping(): Promise<boolean> {
  try {
    const r = await fetch(`${API_BASE_URL}/health`);
    return r.ok;
  } catch {
    return false;
  }
}
