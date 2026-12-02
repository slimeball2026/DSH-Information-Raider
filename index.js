import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { inspectMaterial } from './media.mjs';

export const inject = ['skills', 'tools', 'fs', 'workingDirectory', 'sandboxPolicy', 'sandbox'];

const tool = {
  name: 'information_raider_read',
  description: 'Read captions, transcript files, screen recordings, screenshots and text attachments for a guide. Returns text, timeline locations or workspace image paths. Use transcribe for speech in local audio or video via a configured external ASR service.',
  parameters: {
    type: 'object', additionalProperties: false, required: ['operation', 'source'],
    properties: {
      operation: { type: 'string', enum: ['platform_subtitles', 'video_copy', 'subtitle_file', 'embedded_subtitles', 'burned_subtitles', 'image_ocr', 'storyboard', 'frames', 'document', 'transcribe'] },
      source: { type: 'string', description: 'Workspace file path. Use a Bilibili or YouTube video link for platform_subtitles or video_copy.' },
      part: { type: 'integer', description: 'Bilibili page number. Defaults to the URL parameter or 1.' },
      language: { type: 'string', description: 'YouTube caption language (default en) or ASR language (default provider detection unless configured).' },
      track: { type: 'integer', description: 'Zero-based embedded text subtitle track, default 0.' },
      start: { type: 'number', description: 'Start time in seconds for captions, storyboard or burned subtitles, default 0.' },
      end: { type: 'number', description: 'Exclusive end time in seconds. Transcribe defaults to start plus 45s and accepts windows up to 45s. Storyboard and burned subtitles default to start plus 60s. OCR accepts up to 120s per call.' },
      interval: { type: 'number', description: 'Burned subtitle sampling interval in seconds, default 0.5.' },
      bandTop: { type: 'integer', description: 'Subtitle band top in native video pixels. Provide with bandHeight.' },
      bandHeight: { type: 'integer', description: 'Subtitle band height in native video pixels. Provide with bandTop.' },
      times: { type: 'array', items: { type: 'number' }, description: 'One to twelve absolute video times in seconds for frames.' },
      cells: { type: 'integer', description: 'Storyboard cell count, from 2 to 9. Default 6.' },
      outputDirectory: { type: 'string', description: 'A new directory in the workspace for generated media. A unique directory under deliverables is used by default.' },
      offset: { type: 'integer', description: 'Zero-based page start for document lines or caption cues. Use nextOffset for the next page.' },
      limit: { type: 'integer', description: 'Maximum lines or cues per result, from 1 to 200. Default 80.' }
    }
  },
  output: {
    schema: { type: 'object', additionalProperties: true },
    render: (_args, value) => [{ type: 'text', text: JSON.stringify(value, null, 2) }],
  },
  timeoutMs: 240_000,
};

export async function apply(ctx) {
  const skillUrl = new URL('./skills/information-raider/SKILL.md', import.meta.url);
  const skillPath = fileURLToPath(skillUrl);
  const content = await readFile(skillUrl, 'utf8');
  ctx.effect(() => ctx.skills.register({
    name: 'information-raider',
    description: '把视频、字幕、截图和配套资料整理成实操、学习、查阅或选型文档。',
    source: 'runtime',
    provider: 'information-raider',
    path: skillPath,
    resourceBase: { kind: 'directory', path: fileURLToPath(new URL('.', skillUrl)) },
    content,
  }));
  ctx.effect(() => ctx.tools.register({ ...tool, execute: (args, exec) => inspectMaterial(ctx, args, exec) }));
}
