import { useLocalSearchParams } from 'expo-router';
import { useMemo } from 'react';
import { Image, ScrollView, StyleSheet, Text, View } from 'react-native';
import { AnalyzeResponse } from '../lib/api';
import { colors, radius, spacing } from '../theme';

export default function ResultScreen() {
  const { data, preview } = useLocalSearchParams<{ data: string; preview?: string }>();
  const result = useMemo<AnalyzeResponse | null>(() => {
    try {
      return data ? JSON.parse(data) : null;
    } catch {
      return null;
    }
  }, [data]);

  if (!result) {
    return (
      <View style={styles.center}>
        <Text style={{ color: colors.text }}>No result.</Text>
      </View>
    );
  }

  const v = result.verdict;
  const isAI = v.ai_probability >= 0.5;
  const aiPct = Math.round(v.ai_probability * 100);
  const verdictColor = isAI ? colors.danger : colors.success;

  return (
    <ScrollView contentContainerStyle={{ padding: spacing.lg, gap: spacing.lg, paddingBottom: spacing.xxl }}>
      {!!preview && <Image source={{ uri: preview }} style={styles.preview} />}

      <View style={[styles.verdictCard, { borderColor: verdictColor }]}>
        <Text style={[styles.verdictLabel, { color: verdictColor }]}>{v.label}</Text>
        <Text style={styles.verdictPct}>{aiPct}%</Text>
        <Text style={styles.verdictSub}>AI probability · confidence: {v.confidence}</Text>
        <ProgressBar value={v.ai_probability} color={verdictColor} />
      </View>

      <Section title="File">
        <KV k="Name" v={result.filename} />
        <KV k="Type" v={result.kind.toUpperCase()} />
        <KV k="Size" v={`${(result.size_bytes / 1024).toFixed(1)} KB`} />
      </Section>

      <Section title="Metadata analysis">
        {result.kind === 'image' ? (
          <>
            <KV k="Format" v={result.metadata_analysis?.format ?? '—'} />
            <KV k="Has EXIF" v={String(result.metadata_analysis?.has_exif)} />
            <KV k="EXIF Software" v={result.metadata_analysis?.exif_software ?? '—'} />
            <KV k="Heuristic score" v={String(result.metadata_analysis?.score)} />
            <Indicators items={result.metadata_analysis?.ai_indicators ?? []} />
            {result.metadata_analysis?.png_text && Object.keys(result.metadata_analysis.png_text).length > 0 && (
              <View style={styles.codeBox}>
                <Text style={styles.codeTitle}>PNG text chunks</Text>
                <Text style={styles.codeText}>
                  {JSON.stringify(result.metadata_analysis.png_text, null, 2)}
                </Text>
              </View>
            )}
          </>
        ) : (
          <>
            <KV k="Pages" v={String(result.metadata_analysis?.pages ?? 0)} />
            <KV k="Heuristic score" v={String(result.metadata_analysis?.score)} />
            <Indicators items={result.metadata_analysis?.ai_indicators ?? []} />
            {result.metadata_analysis?.metadata && (
              <View style={styles.codeBox}>
                <Text style={styles.codeTitle}>PDF metadata</Text>
                <Text style={styles.codeText}>
                  {JSON.stringify(result.metadata_analysis.metadata, null, 2)}
                </Text>
              </View>
            )}
          </>
        )}
      </Section>

      {result.kind === 'image' && result.model_analysis && (
        <Section title="Model analysis">
          <KV k="AI score" v={String(result.model_analysis.ai_score ?? '—')} />
          <KV k="Real score" v={String(result.model_analysis.real_score ?? '—')} />
          <KV k="Verdict" v={result.model_analysis.verdict ?? '—'} />
          {result.model_analysis.error && (
            <Text style={styles.error}>{result.model_analysis.error}</Text>
          )}
        </Section>
      )}

      {result.kind === 'pdf' && result.page_results && result.page_results.length > 0 && (
        <Section title={`Per-page analysis (${result.pages_analyzed})`}>
          {result.page_results.map((p: any) => {
            const imgAi = p.model_analysis?.ai_score;
            const txtAi = p.text_analysis?.ai_score;
            const flagged: any[] = p.text_analysis?.flagged_chunks ?? [];
            const flaggedFields: any[] = p.text_analysis?.flagged_fields ?? [];
            const pageIsAI =
              (imgAi != null && imgAi >= 0.5) ||
              (txtAi != null && txtAi >= 0.5) ||
              flaggedFields.length > 0;
            return (
              <View key={p.page} style={[styles.pageCard, pageIsAI && styles.pageCardAI]}>
                {/* Row: page name + scores */}
                <View style={styles.pageRow}>
                  <Text style={styles.pageName}>Page {p.page}</Text>
                  <View style={{ alignItems: 'flex-end', gap: 2 }}>
                    <Text style={styles.pageScore}>
                      Image · AI {imgAi != null ? imgAi.toFixed(4) : '—'} / Real {p.model_analysis?.real_score != null ? p.model_analysis.real_score.toFixed(4) : '—'}
                    </Text>
                    <Text style={[styles.pageScore, txtAi != null && txtAi >= 0.5 ? styles.aiHighlight : null]}>
                      Text · AI {txtAi != null ? (txtAi * 100).toFixed(1) + '%' : p.text_analysis?.skipped ? 'n/a' : '—'}
                      {p.text_analysis?.text_source === 'ocr' ? ' (OCR)' : ''}
                      {p.text_analysis?.text_source === 'embedded' ? ' (text layer)' : ''}
                    </Text>
                  </View>
                </View>

                {/* Flagged AI fields (key/value level) */}
                {flaggedFields.length > 0 && (
                  <View style={styles.flaggedBox}>
                    <Text style={styles.flaggedTitle}>⚠ AI-generated fields detected</Text>
                    {flaggedFields.map((fld: any, fi: number) => (
                      <View key={`f-${fi}`} style={styles.fieldRow}>
                        <View style={styles.fieldHeader}>
                          <Text style={styles.fieldKey}>{fld.key}</Text>
                          <Text style={styles.snippetScore}>{(fld.ai_score * 100).toFixed(0)}% AI</Text>
                        </View>
                        <Text style={styles.fieldValue} numberOfLines={4}>{fld.value}</Text>
                      </View>
                    ))}
                  </View>
                )}

                {/* Flagged text snippets (paragraph level) */}
                {flagged.length > 0 && (
                  <View style={styles.flaggedBox}>
                    <Text style={styles.flaggedTitle}>⚠ AI-written text detected</Text>
                    {flagged.map((chunk: any, ci: number) => (
                      <View key={ci} style={styles.snippetRow}>
                        <Text style={styles.snippetScore}>{(chunk.ai_score * 100).toFixed(0)}% AI</Text>
                        <Text style={styles.snippetText} numberOfLines={4}>{chunk.snippet}</Text>
                      </View>
                    ))}
                  </View>
                )}

                {/* Skipped reason */}
                {p.text_analysis?.skipped && flagged.length === 0 && flaggedFields.length === 0 && (
                  <Text style={styles.skippedNote}>{p.text_analysis.skipped}</Text>
                )}

                {/* Transparency: show what text was actually extracted/OCR'd */}
                {p.text_analysis?.text_excerpt && (
                  <View style={styles.excerptBox}>
                    <Text style={styles.excerptTitle}>
                      Extracted text ({p.text_analysis.text_length} chars)
                      {p.text_analysis.top_chunk
                        ? `  ·  most-AI chunk: ${(p.text_analysis.top_chunk.ai_score * 100).toFixed(1)}%`
                        : ''}
                    </Text>
                    <Text style={styles.excerptText} numberOfLines={6}>
                      {p.text_analysis.text_excerpt}
                    </Text>
                  </View>
                )}
              </View>
            );
          })}
        </Section>
      )}

      {!!result.note && (
        <View style={[styles.section, { borderColor: colors.warning }]}>
          <Text style={{ color: colors.warning }}>{result.note}</Text>
        </View>
      )}
    </ScrollView>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <View style={styles.section}>
      <Text style={styles.sectionTitle}>{title}</Text>
      <View style={{ gap: 6 }}>{children}</View>
    </View>
  );
}

function KV({ k, v }: { k: string; v: string }) {
  return (
    <View style={styles.kvRow}>
      <Text style={styles.kvKey}>{k}</Text>
      <Text style={styles.kvVal} numberOfLines={3}>
        {v}
      </Text>
    </View>
  );
}

function Indicators({ items }: { items: string[] }) {
  if (!items?.length) {
    return <Text style={styles.kvVal}>No AI indicators in metadata.</Text>;
  }
  return (
    <View style={{ gap: 4, marginTop: 4 }}>
      {items.map((s, i) => (
        <View key={i} style={styles.tag}>
          <Text style={styles.tagText}>⚠ {s}</Text>
        </View>
      ))}
    </View>
  );
}

function ProgressBar({ value, color }: { value: number; color: string }) {
  const pct = Math.max(0, Math.min(1, value)) * 100;
  return (
    <View style={styles.barTrack}>
      <View style={[styles.barFill, { width: `${pct}%`, backgroundColor: color }]} />
    </View>
  );
}

const styles = StyleSheet.create({
  center: { flex: 1, alignItems: 'center', justifyContent: 'center' },
  preview: { width: '100%', height: 220, borderRadius: radius.lg, backgroundColor: '#000' },
  verdictCard: {
    backgroundColor: colors.card,
    borderRadius: radius.lg,
    padding: spacing.lg,
    borderWidth: 2,
    alignItems: 'center',
    gap: 6,
  },
  verdictLabel: { fontWeight: '800', letterSpacing: 1, fontSize: 14, textTransform: 'uppercase' },
  verdictPct: { color: colors.text, fontSize: 56, fontWeight: '900', lineHeight: 60 },
  verdictSub: { color: colors.textDim, fontSize: 12 },
  barTrack: {
    width: '100%',
    height: 10,
    backgroundColor: colors.bgElevated,
    borderRadius: 5,
    overflow: 'hidden',
    marginTop: spacing.sm,
  },
  barFill: { height: '100%', borderRadius: 5 },

  section: {
    backgroundColor: colors.card,
    borderRadius: radius.lg,
    padding: spacing.lg,
    borderWidth: 1,
    borderColor: colors.border,
    gap: spacing.sm,
  },
  sectionTitle: { color: colors.text, fontSize: 15, fontWeight: '700', marginBottom: 4 },
  kvRow: { flexDirection: 'row', justifyContent: 'space-between', gap: spacing.md, paddingVertical: 2 },
  kvKey: { color: colors.textDim, fontSize: 13, flexShrink: 0 },
  kvVal: { color: colors.text, fontSize: 13, flex: 1, textAlign: 'right' },

  tag: { backgroundColor: 'rgba(255,92,122,0.12)', borderRadius: radius.sm, padding: spacing.sm },
  tagText: { color: colors.danger, fontSize: 12 },

  codeBox: {
    backgroundColor: colors.bg,
    borderRadius: radius.md,
    padding: spacing.md,
    marginTop: spacing.sm,
    borderWidth: 1,
    borderColor: colors.border,
  },
  codeTitle: { color: colors.textDim, fontSize: 12, marginBottom: 6 },
  codeText: { color: colors.text, fontFamily: 'Courier', fontSize: 11 },

  pageCard: {
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.border,
    padding: spacing.md,
    gap: spacing.sm,
    marginBottom: 4,
  },
  pageCardAI: {
    borderColor: colors.danger,
    backgroundColor: 'rgba(255,92,122,0.05)',
  },
  pageRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'flex-start',
    gap: spacing.md,
  },
  pageName: { color: colors.text, fontWeight: '600', flexShrink: 0 },
  pageScore: { color: colors.textDim, fontSize: 11, textAlign: 'right' },
  aiHighlight: { color: colors.danger, fontWeight: '700' },

  flaggedBox: {
    backgroundColor: 'rgba(255,92,122,0.08)',
    borderRadius: radius.sm,
    padding: spacing.sm,
    gap: spacing.sm,
    marginTop: 2,
  },
  flaggedTitle: { color: colors.danger, fontSize: 12, fontWeight: '700' },
  snippetRow: {
    flexDirection: 'row',
    gap: spacing.sm,
    alignItems: 'flex-start',
    borderTopWidth: 1,
    borderTopColor: 'rgba(255,92,122,0.15)',
    paddingTop: spacing.sm,
  },
  snippetScore: {
    color: colors.danger,
    fontSize: 11,
    fontWeight: '700',
    flexShrink: 0,
    minWidth: 44,
  },
  snippetText: {
    color: colors.text,
    fontSize: 11,
    flex: 1,
    fontFamily: 'Courier',
    lineHeight: 16,
  },
  fieldRow: {
    borderTopWidth: 1,
    borderTopColor: 'rgba(255,92,122,0.15)',
    paddingTop: spacing.sm,
    gap: 4,
  },
  fieldHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  fieldKey: {
    color: colors.text,
    fontSize: 12,
    fontWeight: '700',
    flex: 1,
  },
  fieldValue: {
    color: colors.text,
    fontSize: 11,
    fontFamily: 'Courier',
    lineHeight: 16,
  },
  excerptBox: {
    backgroundColor: colors.bg,
    borderRadius: radius.sm,
    padding: spacing.sm,
    marginTop: 4,
    borderWidth: 1,
    borderColor: colors.border,
  },
  excerptTitle: {
    color: colors.textDim,
    fontSize: 10,
    marginBottom: 4,
    textTransform: 'uppercase',
    letterSpacing: 0.5,
  },
  excerptText: {
    color: colors.text,
    fontSize: 11,
    fontFamily: 'Courier',
    lineHeight: 15,
  },
  skippedNote: { color: colors.textDim, fontSize: 11, fontStyle: 'italic' },

  error: { color: colors.danger, fontSize: 12, marginTop: 4 },
});
