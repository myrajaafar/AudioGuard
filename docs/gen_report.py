"""gen_report.py - builds docs/report.html (figures embedded as base64).

The HTML is then printed to PDF with headless Edge:
  msedge --headless --disable-gpu --no-pdf-header-footer \\
         --print-to-pdf=../project3.pdf docs/report.html
"""

import base64
import os

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "report.html")


def data_uri(name: str) -> str:
    with open(os.path.join(BASE, name), "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()


FIG1 = data_uri("figure1_config.jpg")
FIG2 = data_uri("figure2_results.jpg")

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AudioGuard</title>
<style>
  @page { size: A4; margin: 15mm 15mm; }
  * { box-sizing: border-box; }
  body {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 10pt; line-height: 1.38; color: #111;
    margin: 0; padding: 0;
  }
  h1 { font-size: 16pt; line-height: 1.25; margin: 0 0 1.5mm; text-align: center; }
  .authors { text-align: center; font-style: italic; font-size: 10.5pt;
             margin-bottom: 4mm; }
  h2 { font-size: 11.6pt; margin: 3.5mm 0 1.2mm; }
  h3 { font-size: 10.4pt; margin: 2.8mm 0 0.8mm; }
  p { margin: 0 0 1.5mm; text-align: justify; }
  ul, ol { margin: 0 0 1.5mm; padding-left: 5.5mm; }
  li { margin-bottom: 0.5mm; text-align: justify; }
  table { border-collapse: collapse; width: 100%; font-size: 8.5pt;
          margin: 1.2mm 0 1.5mm; }
  th, td { border: 0.4pt solid #999; padding: 1mm 1.5mm;
           text-align: left; }
  th { background: #eef1f5; font-weight: bold; }
  td.num, th.num { text-align: right; }
  .figs { display: flex; gap: 3mm; margin: 2mm 0 0.6mm; }
  .figs div { flex: 1; text-align: center; }
  .figs img { width: 94%; border: 0.5pt solid #bbb; }
  .cap { font-size: 8.5pt; font-style: italic; text-align: center;
         margin: 0 0 2.5mm; color: #333; }
  .ok { color: #177a44; font-weight: bold; }
  .miss { color: #b03030; font-weight: bold; }
</style>
</head>
<body>

<h1>AudioGuard: an intelligent tool to detect audio plagiarism and
AI-generated voice</h1>
<div class="authors">Mira Jaafar and Rima Hdaya</div>

<h2>1. Introduction</h2>
<p>Audio is everywhere today: music platforms, podcasts, voice messages.
This creates two problems. First, a song or a recording can be copied and
shared without permission, sometimes after small changes like lower volume,
more noise or a different speed. Second, new AI systems can generate a
human-like voice, so fake audio can be used to impersonate someone.</p>
<p>AudioGuard is a web app made with Python and Streamlit. It checks an
audio file in two ways. First, it compares the file with a local library of
reference tracks and reports similar ones. Second, it uses an AI model to
estimate if a speech recording is real or machine-made. The tool gives
signals, not proof.</p>

<h2>2. Objectives</h2>
<p>The main goals of AudioGuard are:</p>
<ul>
<li>Compare a query file with a reference library and find matching
tracks.</li>
<li>Keep working after common changes: offset, noise, lower volume, speed
change and low-pass filtering.</li>
<li>Use a pretrained AI model to separate real speech from synthetic
speech.</li>
<li>Offer a simple interface: pick a file, move the threshold slider,
listen to the clips and read the results.</li>
<li>Test both modules and report real scores.</li>
</ul>

<h2>3. Architecture and system functioning</h2>
<p>The app has two modules and one Streamlit interface.</p>

<h3>3.1. Module 1: audio plagiarism detection</h3>
<p>This module compares a query file with a local library. It uses
<b>acoustic fingerprints</b>. A fingerprint is a short summary of the
sound: two versions of the same track get similar fingerprints, even if
their files differ. The steps are:</p>
<ol>
<li>The user picks a query file (or a built-in sample). The library
fingerprints are computed once and kept in memory.</li>
<li>The query and every reference track are cut into 2-second windows that
overlap by 1 second. This is like splitting a text into sentences.</li>
<li>Each window gets two summaries: a <b>256-bit perceptual hash</b> of its
log-mel spectrogram (64&times;64 grid &rarr; 2D DCT &rarr; 16&times;16 sign
bits against the median), and a <b>50-value feature vector</b> (MFCC
statistics without c0 plus the chroma mean).</li>
<li>Two windows are scored together:
<code>score = 0.5 &times; hash similarity (1 &minus; Hamming/256) + 0.5
&times; cosine similarity of the features</code>.</li>
<li>Each segment keeps its best match. If the score reaches the threshold
set by the user (default <b>0.75</b>), the segment is flagged.</li>
<li>The result shows the best score per track and the <b>coverage</b>:
the part of the query covered by flagged segments, with overlaps counted
once.</li>
</ol>
<p>The features ignore volume, so the &quot;quiet&quot; query still scores
1.000.</p>

<h3>3.2. Module 2: AI-generated voice detection</h3>
<p>This module uses a pretrained model from Hugging Face,
<b>Vansh180/deepfake-audio-wav2vec2</b> (wav2vec2 trained to spot deepfake
audio). The steps are:</p>
<ol>
<li>The user imports a speech clip.</li>
<li>The clip is resampled to 16&nbsp;kHz, as the model expects.</li>
<li>The model returns two scores: <code>real</code> and
<code>fake</code>.</li>
<li>The app shows the top label, its confidence, a progress bar, the full
score table and an audio player.</li>
<li>The verdict is displayed with a clear warning.</li>
</ol>
<p>The result is a probability, not proof of origin.</p>

<h2>4. Technologies used</h2>
<p>AudioGuard is built with <b>Python</b>. <b>Streamlit</b> builds the
interface. <b>Librosa</b> computes spectrograms and features.
<b>NumPy/SciPy</b> synthesise the dataset and compute the DCT.
<b>Matplotlib</b> draws the score chart. <b>SoundFile</b> reads and writes
WAV files. <b>Hugging Face Transformers and PyTorch</b> run the model.
<b>gTTS</b> generates the AI speech samples.</p>

<h2>5. Dataset generation and experimentation</h2>

<h3>5.1. Synthetic audio dataset (module 1)</h3>
<p>The script <code>generate_dataset.py</code> builds the test set with
NumPy/SciPy. Nothing is downloaded, so the set is reproducible and free of
copyright:</p>
<ul>
<li><b>5 original tracks</b> of 6 seconds in <code>database/audio/</code>:
a melody, a rhythm, chords, chirps and a bass line.</li>
<li><b>6 queries</b> in <code>test_queries/</code>: an offset copy, added
noise, lower volume, speed change, low-pass filter, and an unrelated
voice-like clip. Each one has a known answer in
<code>manifest.json</code>.</li>
</ul>

<h3>5.2. Speech dataset (module 2)</h3>
<p>The script <code>generate_ai_samples.py</code> builds two sets of 4
clips in <code>ai_test/</code>: <b>4 real recordings</b> from 4 speakers of
the LibriSpeech corpus (dev-clean, CC&nbsp;BY&nbsp;4.0, see
<code>CREDITS.txt</code>), and <b>4 AI clips</b> synthesised by Google's
neural text-to-speech (through the gTTS library).</p>

<h3>5.3. Choosing the hash</h3>
<p>The first version used a 64-bit hash (8&times;8 DCT, mean threshold).
It failed: the unrelated clip scored <b>0.963</b> against the chirps track,
while true matches scored 0.92 to 1.00. There was no gap. We then compared
4 variants on the same queries. The <b>256-bit version</b> (64&times;64
grid, 16&times;16 DCT, median threshold) won: the worst true match is
<b>0.879</b>, the best wrong match is <b>0.598</b>. This gap of 0.28
justifies the threshold of 0.75.</p>

<h3>5.4. Results &mdash; module 1</h3>
<p>At threshold 0.75, all 6 queries are handled correctly:</p>
<table>
<tr><th>Query (transformation)</th><th>Expected source</th>
<th>Best match found</th><th class="num">Score</th>
<th class="num">Coverage</th><th>Flag</th></tr>
<tr><td>query_01_offset.wav (offset copy)</td><td>ref_01_melody.wav</td>
<td>ref_01_melody.wav</td><td class="num">1.000</td>
<td class="num">100.0&nbsp;%</td><td class="ok">YES</td></tr>
<tr><td>query_02_noise.wav (added noise)</td><td>ref_02_rhythm.wav</td>
<td>ref_02_rhythm.wav</td><td class="num">0.879</td>
<td class="num">100.0&nbsp;%</td><td class="ok">YES</td></tr>
<tr><td>query_03_quiet.wav (volume &minus;)</td><td>ref_03_chords.wav</td>
<td>ref_03_chords.wav</td><td class="num">1.000</td>
<td class="num">100.0&nbsp;%</td><td class="ok">YES</td></tr>
<tr><td>query_04_speed.wav (tempo change)</td><td>ref_04_chirps.wav</td>
<td>ref_04_chirps.wav</td><td class="num">1.000</td>
<td class="num">95.8&nbsp;%</td><td class="ok">YES</td></tr>
<tr><td>query_05_lowpass.wav (low-pass filter)</td><td>ref_05_bass.wav</td>
<td>ref_05_bass.wav</td><td class="num">0.972</td>
<td class="num">100.0&nbsp;%</td><td class="ok">YES</td></tr>
<tr><td>query_06_unrelated.wav (unrelated)</td><td>&mdash; none &mdash;</td>
<td>ref_03_chords.wav</td><td class="num">0.598</td>
<td class="num">0.0&nbsp;%</td><td>no</td></tr>
</table>
<p><b>6/6 correct at threshold 0.75.</b> The unaligned window of the
offset copy still reaches 0.793 (aligned: 1.000). One tail segment of the
speed-changed query sits at the borderline 0.750, so its coverage is
95.8&nbsp;%.</p>

<div class="figs">
<div><img src="__FIG1__" alt="Figure 1">
<div class="cap">Figure 1 &mdash; Configuration: 5 reference clips loaded,
threshold 0.75, query_01_offset.wav selected.</div></div>
<div><img src="__FIG2__" alt="Figure 2">
<div class="cap">Figure 2 &mdash; Results: query flagged (4/4 segments,
best score 1.000, coverage 100&nbsp;%), players, score chart and segment
table.</div></div>
</div>

<h3>5.5. Results &mdash; module 2</h3>
<p>Each of the 8 speech clips was run through the deepfake detector:</p>
<table>
<tr><th>Clip</th><th>Expected</th><th>Predicted</th>
<th class="num">Confidence</th><th></th></tr>
<tr><td>real_01.wav</td><td>real</td><td>real</td>
<td class="num">0.9248</td><td class="ok">OK</td></tr>
<tr><td>real_02.wav</td><td>real</td><td>real</td>
<td class="num">0.9240</td><td class="ok">OK</td></tr>
<tr><td>real_03.wav</td><td>real</td><td>real</td>
<td class="num">0.9001</td><td class="ok">OK</td></tr>
<tr><td>real_04.wav</td><td>real</td><td>real</td>
<td class="num">0.9302</td><td class="ok">OK</td></tr>
<tr><td>ai_01.wav</td><td>fake</td><td>fake</td>
<td class="num">0.6192</td><td class="ok">OK</td></tr>
<tr><td>ai_02.wav</td><td>fake</td><td>fake</td>
<td class="num">0.5963</td><td class="ok">OK</td></tr>
<tr><td>ai_03.wav</td><td>fake</td><td>fake</td>
<td class="num">0.5142</td><td class="ok">OK</td></tr>
<tr><td>ai_04.wav</td><td>fake</td><td>real</td>
<td class="num">0.6008</td><td class="miss">MISS</td></tr>
</table>
<p><b>7/8 correct (87.5&nbsp;%).</b> All 4 real clips are judged real
(0.900&ndash;0.930) and 3 of the 4 AI clips are judged fake
(0.51&ndash;0.62). The error on ai_04.wav shows that confidence is often
lower on synthetic speech, so the verdict must stay a hint.</p>

<h2>6. Limitations and perspectives</h2>
<p>AudioGuard has limits. First, module 1 only searches the local library,
not the whole Web. Strong changes like re-mixing or pitch shifting could
drop segments below the threshold (the speed query already reaches only
0.750). Very short clips are padded to 2 seconds. Second, module 2 makes
mistakes: 1 of 8 clips was wrong in our tests, and the model knows only
the fake voices it was trained on. A confidence value is never a
certificate.</p>
<p>Possible improvements: faster search with nearest-neighbour indexing,
features that survive pitch changes, and a text module that compares
recognised speech with reference texts (the audio version of TF-IDF). We
could also test on more TTS systems and report precision, recall and
F1-score, and add provenance metadata like C2PA.</p>

<h2>7. Conclusion</h2>
<p>AudioGuard brings two tools into one app: audio similarity with
acoustic fingerprints, and AI speech classification with a pretrained
model. On our test sets it solves 6 of 6 plagiarism queries at threshold
0.75 (true matches 0.879&ndash;1.000, unrelated 0.598) and 7 of 8 speech
clips (87.5&nbsp;%). This prototype shows how audio processing and
pretrained AI can work together. Both outputs are probabilities, not
proof, and could be improved with larger datasets and more advanced
methods.</p>

</body>
</html>
"""

with open(OUT, "w", encoding="utf-8") as f:
    f.write(HTML.replace("__FIG1__", FIG1).replace("__FIG2__", FIG2))
print("wrote", OUT, os.path.getsize(OUT), "bytes")
