(function () {
  'use strict';

  // Sections in display order
  var SECTIONS = [
    { key: 'pytorch',     label: 'PyTorch'     },
    { key: 'lightning',   label: 'Lightning'   },
    { key: 'ultralytics', label: 'Ultralytics' },
    { key: 'usecase',     label: 'Usecases'    }
  ];

  // URLs are root-relative (from the doc root), prefixed with content_root at render time
  // Base for "Open in Colab" links (notebooks live under examples/Notebooks).
  var COLAB = 'https://colab.research.google.com/github/GrayboxTech/weightslab/blob/main/weightslab/examples/Notebooks/';

  var EXAMPLES = [
    {
      badge: 'PyTorch', color: 'pytorch',
      title: 'Classification, MNIST',
      desc: 'CNN digit classifier on MNIST. Register hyperparameters, monitor per-sample loss, and use the deny-aware sampler to focus on hard examples.',
      tags: ['classification', 'supervised', 'mnist', 'cnn'],
      url: 'examples/pytorch/classification.html',
      colab: COLAB + 'PyTorch/wl-classification.ipynb'
    },
    {
      badge: 'PyTorch', color: 'pytorch',
      title: 'Classification, Fashion-MNIST + UMAP',
      desc: 'Train with the live parametric UMAP, reload the 1000-step weights, discard the lowest-loss samples, then compare a PCA you write yourself with the UMAP.',
      tags: ['classification', 'fashion-mnist', 'projection', 'umap', 'pca', 'checkpoint', 'beta'],
      url: 'examples/pytorch/fashion_mnist_umap.html'
    },
    {
      badge: 'PyTorch', color: 'pytorch',
      title: 'Segmentation, BDD100k',
      desc: 'Per-pixel semantic segmentation with a UNet. Track per-sample IoU and visualise mask overlays directly in the studio.',
      tags: ['segmentation', 'semantic', 'bdd100k', 'masks', 'dense prediction'],
      url: 'examples/pytorch/segmentation.html',
      colab: COLAB + 'PyTorch/wl-segmentation.ipynb'
    },
    {
      badge: 'PyTorch', color: 'pytorch',
      title: 'Detection, Penn-Fudan',
      desc: 'Bounding-box detection on Penn-Fudan pedestrians. Per-instance multi-index dataframe with (sample_id, annotation_id) keys.',
      tags: ['detection', 'object detection', 'bounding boxes', 'penn-fudan'],
      url: 'examples/pytorch/detection.html',
      colab: COLAB + 'PyTorch/wl-detection.ipynb'
    },
    {
      badge: 'PyTorch', color: 'pytorch',
      title: 'Clustering, Face Recognition',
      desc: 'Metric learning with triplet loss on face datasets. Store and explore high-dimensional embeddings per sample in the studio.',
      tags: ['clustering', 'unsupervised', 'embeddings', 'face recognition', 'metric learning'],
      url: 'examples/pytorch/clustering.html',
      colab: COLAB + 'PyTorch/wl-clustering.ipynb'
    },
    {
      badge: 'PyTorch', color: 'pytorch',
      title: 'Generation / Anomaly Detection',
      desc: 'Unsupervised anomaly detection on MVTec with a multi-task UNet. Monitor reconstruction quality and per-sample anomaly scores.',
      tags: ['anomaly detection', 'generation', 'unsupervised', 'mvtec', 'reconstruction'],
      url: 'examples/pytorch/generation.html',
      colab: COLAB + 'PyTorch/wl-generation.ipynb'
    },
    {
      badge: 'PyTorch', color: 'pytorch',
      title: 'Language Model, tiny Shakespeare',
      desc: "A character-level GPT (Karpathy's nanoGPT or microgpt) on tiny Shakespeare. Each 64-character window is a sample: sort them by loss, watch the attention heads in the Modeling tab, and read generated text as it trains.",
      tags: ['language model', 'llm', 'transformer', 'gpt', 'text', 'shakespeare'],
      url: 'examples/pytorch/shakespeare_char.html'
    },
    {
      badge: 'PyTorch', color: 'pytorch',
      title: 'LLM training steps: pre-training, SFT, RL',
      desc: 'The three stages of training a chat LLM on one small GPT: pre-training on tiny Shakespeare, supervised fine-tuning on prompt / answer pairs (loss on the answer only), then GRPO reinforcement learning on a programmatic reward with a KL leash. Each step is a WeightsLab run.',
      tags: ['language model', 'llm', 'transformer', 'gpt', 'sft', 'rl', 'grpo', 'reinforcement learning', 'shakespeare'],
      url: 'examples/pytorch/shakespeare_llm.html'
    },
    {
      badge: 'Lightning', color: 'lightning',
      title: 'Classification, MNIST (Lightning)',
      desc: 'Same MNIST classification wrapped in a LightningModule. WeightsLab hooks replace only the guard functions, the rest is unchanged.',
      tags: ['classification', 'supervised', 'mnist', 'pytorch lightning'],
      url: 'examples/lightning/classification.html'
    },
    {
      badge: 'Ultralytics', color: 'ultralytics',
      title: 'Detection, YOLO',
      desc: 'Drop-in WLAwareTrainer for YOLO training. Track mAP, per-image loss, and discard low-quality samples without touching the model.',
      tags: ['detection', 'yolo', 'object detection', 'mAP'],
      url: 'examples/ultralytics/detection.html',
      colab: COLAB + 'Ultralytics/wl-how-to-train-ultralytics-yolo-on-kitti-detection-dataset.ipynb'
    },
    {
      badge: 'Usecase', color: 'usecase',
      title: 'LiDAR Detection, 2D and 3D',
      desc: 'Point-cloud BEV previews, dual 2D/3D bounding box signals, streaming GetPointCloud RPC, and an interactive three.js 3D viewer.',
      tags: ['lidar', 'point cloud', '3d detection', 'bev', 'streaming'],
      url: 'examples/usecases/lidar_detection.html'
    },
    {
      badge: 'Usecase', color: 'usecase',
      title: 'Loss-Shape Classification',
      desc: 'Dynamic subscribed signal that classifies each sample\'s loss trajectory (monotonic, U-shape, spiked, …) and auto-tags it.',
      tags: ['loss analysis', 'signal', 'categorical tag', 'per-sample', 'trajectory'],
      url: 'examples/usecases/loss_shape_classification.html',
      colab: COLAB + 'Usecases/wl-segmentation-loss-shapes-classification.ipynb'
    },
    {
      badge: 'Usecase', color: 'usecase',
      title: 'Model Signals, Fashion-MNIST',
      desc: 'Per-step training dynamics: global and per-layer gradient norms, weight norms and activation statistics, from one argument on the model wrap.',
      tags: ['model signals', 'gradient norm', 'activations', 'per-layer', 'training dynamics'],
      url: 'examples/usecases/model_signals.html'
    },
    {
      badge: 'Usecase', color: 'usecase',
      title: 'Projections, Fashion-MNIST',
      desc: 'The built-in live UMAP while training, then a run that pauses itself at convergence and plugs a notebook-written t-SNE into the Projection Board.',
      tags: ['projection', 'umap', 't-sne', 'notebook', 'beta'],
      url: 'examples/usecases/projection_fashion_mnist.html'
    }
  ];

  var FILTERS = [
    { label: 'All',         color: null          },
    { label: 'PyTorch',     color: 'pytorch'     },
    { label: 'Lightning',   color: 'lightning'   },
    { label: 'Ultralytics', color: 'ultralytics' },
    { label: 'Usecase',     color: 'usecase'     }
  ];

  function esc(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  function buildCard(ex, baseUrl) {
    var tagsHtml = ex.tags.map(function (t) {
      return '<span class="wl-eg-tag">' + esc(t) + '</span>';
    }).join('');
    var search = (ex.title + ' ' + ex.tags.join(' ')).toLowerCase();
    var href = baseUrl + '/' + ex.url;
    // "Open in Colab" badge, bottom-right, as a sibling of the card link (an
    // <a> cannot be nested inside another <a>). Only for examples with a notebook.
    var colabHtml = ex.colab
      ? '<a class="wl-eg-colab" href="' + esc(ex.colab) + '" target="_blank" rel="noopener noreferrer" title="Open in Google Colab" aria-label="Open in Google Colab">' +
          '<img src="https://colab.research.google.com/img/colab_favicon_256px.png" alt="Open in Colab">' +
        '</a>'
      : '';
    // The wrapper carries the filter data so the whole card (badge included)
    // shows/hides together.
    return (
      '<div class="wl-eg-cardwrap" data-search="' + esc(search) + '" data-color="' + esc(ex.color) + '">' +
        '<a class="wl-eg-card" href="' + esc(href) + '">' +
          '<span class="wl-eg-badge wl-eg-badge--' + ex.color + '">' + esc(ex.badge) + '</span>' +
          '<p class="wl-eg-title">' + esc(ex.title) + '</p>' +
          '<p class="wl-eg-desc">' + esc(ex.desc) + '</p>' +
          '<div class="wl-eg-tags">' + tagsHtml + '</div>' +
        '</a>' +
        colabHtml +
      '</div>'
    );
  }

  function render() {
    var root = document.getElementById('wl-examples-gallery');
    if (!root) return;

    // Pre-filter: category pages set data-filter="pytorch" etc. on the div
    var preFilter = root.dataset.filter || null;

    // Base URL: resolve example links from any page depth using content_root
    var contentRoot = (document.documentElement.dataset.content_root || './').replace(/\/+$/, '');

    // ── Filter pills ─────────────────────────────────────────────────────────
    var filterBtns = FILTERS.map(function (f) {
      var colorAttr = f.color ? ' data-color="' + esc(f.color) + '"' : '';
      // Pre-select: "All" when no preFilter, or the matching framework button
      var isActive = preFilter ? f.color === preFilter : f.color === null;
      var activeClass = isActive ? ' wl-eg-filter--active' : '';
      return '<button class="wl-eg-filter-btn' + activeClass + '"' + colorAttr + '>' + esc(f.label) + '</button>';
    }).join('');

    // ── Sections ─────────────────────────────────────────────────────────────
    var sectionsHtml = SECTIONS.map(function (sec) {
      var cards = EXAMPLES.filter(function (ex) { return ex.color === sec.key; });
      if (!cards.length) return '';
      return (
        '<div class="wl-eg-section" data-section="' + esc(sec.key) + '">' +
          '<h2 class="wl-eg-section-title">' +
            '<span class="wl-eg-badge wl-eg-badge--' + esc(sec.key) + '">' + esc(sec.label) + '</span>' +
          '</h2>' +
          '<div class="wl-eg-grid">' +
            cards.map(function (ex) { return buildCard(ex, contentRoot); }).join('') +
          '</div>' +
        '</div>'
      );
    }).join('');

    root.innerHTML =
      '<div class="wl-eg-toolbar">' +
        '<div class="wl-eg-search-wrap">' +
          '<svg class="wl-eg-search-icon" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8">' +
            '<circle cx="8.5" cy="8.5" r="5.5"/>' +
            '<line x1="13" y1="13" x2="18" y2="18"/>' +
          '</svg>' +
          '<input id="wl-eg-input" class="wl-eg-search-input" type="search" autocomplete="off"' +
            ' placeholder="Search by task, framework or keyword…"/>' +
        '</div>' +
        '<div class="wl-eg-filters" role="group" aria-label="Filter by framework">' +
          filterBtns +
        '</div>' +
      '</div>' +
      sectionsHtml +
      '<p class="wl-eg-empty" id="wl-eg-empty" style="display:none">No examples match your search.</p>';

    // ── Filter logic ─────────────────────────────────────────────────────────
    var activeColor = preFilter;

    function applyFilters() {
      var q = document.getElementById('wl-eg-input').value.toLowerCase().trim();
      var totalVisible = 0;

      document.querySelectorAll('.wl-eg-section').forEach(function (section) {
        var cards = section.querySelectorAll('.wl-eg-cardwrap');
        var sectionVisible = 0;
        cards.forEach(function (c) {
          var matchText  = !q || c.dataset.search.indexOf(q) !== -1;
          var matchColor = !activeColor || c.dataset.color === activeColor;
          var show = matchText && matchColor;
          c.style.display = show ? '' : 'none';
          if (show) sectionVisible++;
        });
        // Hide the whole section block when none of its cards match
        section.style.display = sectionVisible === 0 ? 'none' : '';
        totalVisible += sectionVisible;
      });

      document.getElementById('wl-eg-empty').style.display = totalVisible === 0 ? '' : 'none';
    }

    document.getElementById('wl-eg-input').addEventListener('input', applyFilters);

    // Apply pre-filter immediately on category pages
    if (preFilter) applyFilters();

    document.querySelectorAll('.wl-eg-filter-btn').forEach(function (btn) {
      btn.addEventListener('click', function () {
        document.querySelectorAll('.wl-eg-filter-btn').forEach(function (b) {
          b.classList.remove('wl-eg-filter--active');
        });
        btn.classList.add('wl-eg-filter--active');
        activeColor = btn.dataset.color || null;
        applyFilters();
      });
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', render);
  } else {
    render();
  }
})();
