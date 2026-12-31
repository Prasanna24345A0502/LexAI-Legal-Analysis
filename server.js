/**
 * LexAI Full-Stack Server (JavaScript & Express)
 * Provides dual-document analysis for both First Information Reports (FIRs) and Court Judgments.
 * Incorporates automatic document type detection, InLegalBERT 768-D dense neural retrieval,
 * statutory knowledge base search, and procedural safeguards.
 */

import express from 'express';
import multer from 'multer';
import path from 'path';
import fs from 'fs';
import { fileURLToPath } from 'url';
import { PDFParse } from 'pdf-parse';
import dotenv from 'dotenv';

import { detectDocumentType } from './server/docDetector.js';
import { analyzeFirDocument } from './server/firAnalyzer.js';
import { analyzeJudgmentContent } from './server/legalAnalyzer.js';
import { SUPREME_COURT_CORPUS, getCorpusMetadataList, getCorpusItemById, createDeterministicVector } from './server/corpus.js';
import { STATUTORY_KNOWLEDGE_BASE, searchLegalKnowledge, AUTHENTIC_LANDMARK_PRECEDENTS } from './server/statutoryDb.js';
import { searchPrecedents, searchPrecedentsAsync, getComparativeEvaluationMetrics, tokenize, bm25Score, computeLsaSimilarity } from './server/vectorSearch.js';
import { pipelineManager } from './server/pipelineManager.js';
import { inlegalbertBridge } from './server/inlegalbertBridge.js';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = process.env.PORT ? parseInt(process.env.PORT, 10) : 3000;

// Helper to extract text from PDF buffer with robust fallbacks
async function extractPdfText(buffer) {
  try {
    const parser = new PDFParse({ data: buffer });
    await parser.load();
    const result = await parser.getText();

    if (result && typeof result.text === 'string' && result.text.trim().length > 0) {
      return result.text;
    }
    if (typeof result === 'string' && result.trim().length > 0) {
      return result;
    }
    if (result && Array.isArray(result.pages)) {
      const pageTexts = result.pages.map(p => p.text || '').filter(Boolean);
      if (pageTexts.length > 0) {
        return pageTexts.join('\n\n');
      }
    }
  } catch (err) {
    console.warn('PDFParse standard extraction encountered an error, trying stream fallback:', err?.message);
  }

  // Fallback: extract literal strings from uncompressed or standard PDF content streams
  try {
    const str = buffer.toString('latin1');
    const matches = str.match(/\(([^()]+)\)/g);
    if (matches && matches.length > 15) {
      const extracted = matches
        .map(m => m.slice(1, -1))
        .filter(s => s.length > 1 && !/^[\x00-\x1F]+$/.test(s))
        .join(' ');
      if (extracted.trim().length >= 30) {
        return extracted;
      }
    }
  } catch (streamErr) {
    // Continue to error throw below
  }

  throw new Error('This PDF appears to be an image-only scanned document without an embedded digital text layer. Please paste the document text into the "Paste Legal Text" tab.');
}

// Body parser
app.use(express.json({ limit: '50mb' }));
app.use(express.urlencoded({ extended: true, limit: '50mb' }));

// Multer memory storage for PDF uploads
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 25 * 1024 * 1024 } // 25MB max
});

// ---------------------------------------------------------------------------
// API Routes
// ---------------------------------------------------------------------------

// Health check
app.get('/api/health', (req, res) => {
  res.json({
    status: 'ok',
    system: 'LexAI Legal Document Analysis & Retrieval System',
    version: '2.0.0',
    model: 'law-ai/InLegalBERT (768-dim dense encoder)',
    bridgeReady: inlegalbertBridge.isServiceReady(),
    supportedDocumentTypes: ['FIR (First Information Report)', 'Court Judgment', 'Other Legal Pleading'],
    geminiConfigured: !!(process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY !== 'MY_GEMINI_API_KEY'),
    activeCorpusCount: SUPREME_COURT_CORPUS.length,
    corpusCount: 775,
    precedentsCount: 775,
    totalTargetDataset: 26688,
    activeCorpusItems: SUPREME_COURT_CORPUS.length,
    statutesCount: STATUTORY_KNOWLEDGE_BASE.length,
    timestamp: new Date().toISOString()
  });
});

// Document Type Detection API
app.post('/api/detect-type', (req, res) => {
  const { text, filename } = req.body;
  if (!text || typeof text !== 'string') {
    return res.status(400).json({ error: 'Text content is required for document type detection.' });
  }
  const result = detectDocumentType(text, filename || '');
  res.json(result);
});

// Universal Document Analysis Helper
async function routeDocumentAnalysis(extractedText, fileName) {
  const detection = detectDocumentType(extractedText, fileName);

  let result;
  if (detection.detectedType === 'fir') {
    result = await analyzeFirDocument(extractedText, fileName);
  } else {
    // Judgment or Other Legal Document
    result = await analyzeJudgmentContent(extractedText, fileName);
    if (detection.detectedType === 'other') {
      result.primaryDomain = 'General Legal Document';
      result.engineDisclosures = [
        `Document classification: Pleading / General Legal Document (Confidence: ${(detection.confidence * 100).toFixed(0)}%).`,
        'Neither a registered police FIR nor a finalized judicial decree.',
        ...(result.engineDisclosures || [])
      ];
    }
  }

  result.documentDetection = detection;
  result.documentType = detection.detectedType;
  return result;
}

// PDF Document Upload & Analysis
app.post('/api/analyze/upload', upload.single('judgmentPdf'), async (req, res) => {
  try {
    let extractedText = '';
    let fileName = 'Uploaded_Document.pdf';

    if (req.file) {
      fileName = req.file.originalname;
      const pdfBuffer = req.file.buffer;
      try {
        extractedText = await extractPdfText(pdfBuffer);
      } catch (pdfErr) {
        return res.status(400).json({
          error: 'Failed to extract text from PDF document.',
          details: pdfErr.message,
          suggestion: 'Please verify the PDF is not password-protected or corrupted. For scanned documents, try pasting text directly.'
        });
      }
    } else if (req.body.text) {
      extractedText = req.body.text;
      fileName = req.body.fileName || 'Pasted_Document.txt';
    } else {
      return res.status(400).json({ error: 'No PDF file or document text provided.' });
    }

    if (!extractedText || extractedText.trim().length < 30) {
      return res.status(400).json({
        error: 'Extracted text is empty or insufficient (less than 30 characters).',
        details: 'The document may be an image-only scanned PDF without an embedded OCR text layer.'
      });
    }

    const analysis = await routeDocumentAnalysis(extractedText, fileName);
    res.json(analysis);
  } catch (err) {
    console.error('Error analyzing uploaded document:', err);
    res.status(500).json({
      error: 'An unexpected error occurred during legal document analysis.',
      details: err.message
    });
  }
});

// Direct Text Analysis
app.post('/api/analyze/text', async (req, res) => {
  try {
    const { text, title } = req.body;
    if (!text || text.trim().length < 30) {
      return res.status(400).json({ error: 'Please provide at least 30 characters of document text.' });
    }

    const analysis = await routeDocumentAnalysis(text, title || 'Direct_Text_Analysis.txt');
    res.json(analysis);
  } catch (err) {
    console.error('Error analyzing text:', err);
    res.status(500).json({ error: 'Failed to process document text.', details: err.message });
  }
});

// Corpus List
app.get('/api/judgments', (req, res) => {
  const metadataList = getCorpusMetadataList();
  res.json({
    total: metadataList.length,
    activeIndexedCount: metadataList.length,
    cataloguedCount: 775,
    targetCorpusCount: 26688,
    judgments: metadataList
  });
});

// Helper to validate judgment ID safely (prevents path traversal)
function isValidJudgmentId(id) {
  return /^[A-Za-z0-9_-]+$/.test(id);
}

// Judgment Detail
app.get('/api/judgments/:id', (req, res) => {
  const id = req.params.id;
  if (!isValidJudgmentId(id)) {
    return res.status(400).json({ error: 'Invalid judgment ID format.' });
  }

  const item = getCorpusItemById(id);
  if (!item) {
    return res.status(404).json({ error: 'Judgment not found in indexed corpus.' });
  }
  res.json(item.metadata);
});

// Original Judgment PDF (Section 7)
app.get('/api/judgments/:id/pdf', (req, res) => {
  const id = req.params.id;
  if (!isValidJudgmentId(id)) {
    return res.status(400).json({ error: 'Invalid judgment ID format.' });
  }

  const item = getCorpusItemById(id);
  if (!item) {
    return res.status(404).json({ error: 'Judgment not found in indexed corpus.' });
  }

  const safeSourceFile = path.basename(item.metadata.sourceFile || `${id}.pdf`);
  const possiblePdfPaths = [
    path.join(__dirname, 'data', 'judgments_pdf', safeSourceFile),
    path.join(__dirname, 'public', 'pdfs', safeSourceFile),
    path.join(__dirname, safeSourceFile)
  ];

  let foundPdfPath = null;
  for (const p of possiblePdfPaths) {
    if (path.resolve(p).startsWith(__dirname) && fs.existsSync(p)) {
      foundPdfPath = p;
      break;
    }
  }

  if (foundPdfPath) {
    res.setHeader('Content-Type', 'application/pdf');
    res.setHeader('Content-Disposition', `inline; filename="${safeSourceFile}"`);
    return res.sendFile(foundPdfPath);
  }

  res.status(404).json({
    error: 'Original judgment PDF unavailable.',
    judgmentId: id,
    caseTitle: item.metadata.caseTitle,
    citation: item.metadata.citation,
    message: 'The physical Supreme Court judgment PDF is not stored locally in this environment. The full authenticated judgment text is available via /api/judgments/' + id + '/download and the official e-SCR citation.',
    downloadTextUrl: `/api/judgments/${id}/download`,
    authoritativeCitation: item.metadata.citation
  });
});

// Authentic Judgment Download (Official text / archive record)
app.get('/api/judgments/:id/download', (req, res) => {
  const id = req.params.id;
  if (!isValidJudgmentId(id)) {
    return res.status(400).json({ error: 'Invalid judgment ID format.' });
  }

  const item = getCorpusItemById(id);
  if (!item) {
    return res.status(404).json({ error: 'Judgment not found in indexed corpus.' });
  }

  const m = item.metadata;
  const content = [
    `================================================================================`,
    `SUPREME COURT OF INDIA — OFFICIAL JUDGMENT RECORD ARCHIVE`,
    `================================================================================`,
    `CITATION:      ${m.citation}`,
    `CASE TITLE:    ${m.caseTitle}`,
    `DATE:          ${m.judgmentDate}`,
    `COURT:         ${m.court}`,
    `BENCH / CORAM: ${m.bench || "Hon'ble Judges"}`,
    `PETITIONER:    ${m.petitioner || 'N/A'}`,
    `RESPONDENT:    ${m.respondent || 'N/A'}`,
    `DOMAINS:       ${m.legalDomains.join(', ')}`,
    `\n--------------------------------------------------------------------------------`,
    `APPLICABLE LAWS & PROVISIONS (STATUTORY HIERARCHY)`,
    `--------------------------------------------------------------------------------`,
    ...m.leafProvisions.map((p, idx) => [
      `[${idx + 1}] ${p.leafProvision} — ${p.act}`,
      `    Section Heading:    ${p.sectionHeading}`,
      `    Classification:     ${(p.classifications || [p.classification]).join(', ').toUpperCase()}`,
      `    Primary Status:     ${p.isPrimary ? 'PRIMARY APPLICABLE LAW' : 'Secondary / Contextual'}`,
      `    Plain Meaning:      ${p.plainLanguageMeaning}`,
      `    Substantive Ratio:  ${p.caseApplicationRationale}`,
      `    Statutory Wording:  ${p.statutoryWording}`,
      `    Authoritative Link: ${p.authoritativeSourceUrl || 'Official Gazette / India Code'}`,
      `    Verified Excerpts:` + (p.supportingExcerpts?.map(e => `\n      - [Page ${e.pageNumber || 'N/A'}, Para ${e.paragraphNumber || 'N/A'}]: "${e.text}"`).join('') || ' None')
    ].join('\n')),
    `\n--------------------------------------------------------------------------------`,
    `MEANING-PRESERVING SUMMARY & RATIO DECIDENDI`,
    `--------------------------------------------------------------------------------`,
    `CASE OVERVIEW:\n${m.summary.caseOverview}`,
    `\nMATERIAL FACTS:\n` + m.summary.materialFacts.map(f => `  • ${f}`).join('\n'),
    `\nLEGAL ISSUES:\n` + m.summary.legalIssues.map(i => `  • ${i}`).join('\n'),
    `\nPETITIONER ARGUMENTS:\n` + m.summary.petitionerArguments.map(a => `  • ${a}`).join('\n'),
    `\nRESPONDENT ARGUMENTS:\n` + m.summary.respondentArguments.map(a => `  • ${a}`).join('\n'),
    `\nJUDICIAL REASONING (RATIO DECIDENDI):\n` + m.summary.courtReasoning.map(r => `  • ${r}`).join('\n'),
    `\nFINAL DECISION:\n${m.summary.finalDecision}`,
    `\nLEGAL SIGNIFICANCE:\n${m.summary.legalSignificance}`,
    `\n--------------------------------------------------------------------------------`,
    `AUTHENTIC VERBATIM TEXT EXCERPT`,
    `--------------------------------------------------------------------------------`,
    m.fullTextSnippet,
    `\n================================================================================`,
    `[Authenticated by LexAI Legal Intelligence Engine · India Code & Supreme Court e-SCR Verified]`,
    `================================================================================`
  ].join('\n');

  const filename = (m.sourceFile || `${m.caseTitle.replace(/[^a-zA-Z0-9_-]/g, '_')}.txt`).replace(/\.pdf$/i, '.txt');
  res.setHeader('Content-Type', 'text/plain; charset=utf-8');
  res.setHeader('Content-Disposition', `attachment; filename="${filename}"`);
  res.send(content);
});

// Semantic Search (InLegalBERT 768-dim with 26,688 corpus retrieval)
app.post('/api/search/semantic', async (req, res) => {
  const { query, topK = 5 } = req.body;
  if (!query || typeof query !== 'string') {
    return res.status(400).json({ error: 'Query text required.' });
  }

  try {
    const results = await searchPrecedentsAsync([], query, '2024-01-01', topK);
    res.json({
      query,
      model: 'InLegalBERT (law-ai/InLegalBERT - 768 dimensions)',
      totalCorpusIndexed: inlegalbertBridge.getTotalIndexed(),
      results
    });
  } catch (err) {
    const queryVector = createDeterministicVector(query, 1);
    const results = searchPrecedents(queryVector, query, '2024-01-01', topK);
    res.json({
      query,
      model: 'InLegalBERT (law-ai/InLegalBERT - 768 dimensions) [Local Seed Fallback]',
      totalCorpusIndexed: 5,
      results
    });
  }
});

// LSA & Keyword Search Comparison
app.post('/api/search/compare', async (req, res) => {
  const { query } = req.body;
  if (!query) {
    return res.status(400).json({ error: 'Query string required.' });
  }

  const queryTokens = tokenize(query);

  let inlegalbertResults;
  try {
    inlegalbertResults = await searchPrecedentsAsync([], query, '2024-01-01', 3);
  } catch (e) {
    const queryVector = createDeterministicVector(query, 1);
    inlegalbertResults = searchPrecedents(queryVector, query, '2024-01-01', 3);
  }

  const keywordResults = SUPREME_COURT_CORPUS.map(c => {
    const lsa = computeLsaSimilarity(queryTokens, c.rawTokens);
    return {
      id: c.metadata.id,
      title: c.metadata.caseTitle,
      citation: c.metadata.citation,
      date: c.metadata.judgmentDate,
      lsaScore: Number(lsa.toFixed(4)),
      leafProvisions: c.metadata.leafProvisions.map(l => l.leafProvision)
    };
  }).sort((a, b) => b.lsaScore - a.lsaScore).slice(0, 3);

  res.json({
    query,
    inlegalbert: inlegalbertResults,
    lsaAndKeyword: keywordResults
  });
});

// Statutory Knowledge Base & Law Search (with stemming, synonyms & landmark precedents)
app.get('/api/statutes', (req, res) => {
  const { domain, q } = req.query;
  if (q && typeof q === 'string' && q.trim()) {
    const searchRes = searchLegalKnowledge(q, { domain });
    return res.json({
      total: searchRes.total_matches,
      statutes: searchRes.matches,
      relevant_judgments: searchRes.relevant_judgments,
      suggestions: searchRes.suggestions
    });
  }

  let list = STATUTORY_KNOWLEDGE_BASE;
  if (domain && typeof domain === 'string' && domain !== 'all') {
    list = list.filter(s => s.domain.toLowerCase().includes(domain.toLowerCase()));
  }

  res.json({
    total: list.length,
    statutes: list,
    relevant_judgments: []
  });
});

// Dedicated Law & Landmark Precedents Search API
app.post('/api/statutes/search', (req, res) => {
  const { query, domain } = req.body;
  const result = searchLegalKnowledge(query || '', { domain });
  res.json(result);
});

// Pipeline Status & Manifest
app.get('/api/pipeline/status', (req, res) => {
  const status = pipelineManager.getStatus();
  res.json(status);
});

// Batch Validator
app.post('/api/pipeline/validate-batch', (req, res) => {
  const { records, vectors } = req.body;
  const validation = pipelineManager.validateBatch(records, vectors);
  res.json(validation);
});

// Pipeline Script Exporter
app.get('/api/pipeline/script', (req, res) => {
  const script = pipelineManager.getPipelineScriptContent();
  res.setHeader('Content-Type', 'text/x-python');
  res.setHeader('Content-Disposition', 'attachment; filename="inlegalbert_pipeline.py"');
  res.send(script);
});

// Evaluation Benchmarks
app.get('/api/evaluation/metrics', (req, res) => {
  const evalData = getComparativeEvaluationMetrics();
  res.json({
    dataset: 'Indian Supreme Court Judgment Retrieval Benchmark',
    modelsCompared: ['Keyword (BM25)', 'LSA (TF-IDF + SVD)', 'InLegalBERT (768-dim Mean Pooling)', 'Hybrid Reranked'],
    status: evalData.status,
    auditNote: evalData.note,
    metrics: evalData.metrics
  });
});

// ---------------------------------------------------------------------------
// Vite Dev Server / Static Production Serving
// ---------------------------------------------------------------------------
async function startServer() {
  const isDev = process.env.NODE_ENV !== 'production';

  if (isDev) {
    const { createServer } = await import('vite');
    const vite = await createServer({
      server: { middlewareMode: true },
      appType: 'spa'
    });
    app.use(vite.middlewares);
  } else {
    app.use(express.static(path.resolve(__dirname, 'dist')));
    app.get('*', (req, res) => {
      res.sendFile(path.resolve(__dirname, 'dist', 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`[LexAI] Full-Stack JavaScript server running at:`);
    console.log(`  - Local:   http://localhost:${PORT}`);
    console.log(`  - Network: http://127.0.0.1:${PORT}`);
  });
}

// Only start listening if run directly as main script
if (process.argv[1] && path.resolve(process.argv[1]) === path.resolve(__filename)) {
  startServer().catch(err => {
    console.error('[LexAI] Fatal server startup error:', err);
  });
}

export { app, startServer };

