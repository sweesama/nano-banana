const ltr = (value) => '<span dir="ltr" class="ltr">' + value + '</span>';
const text = {};
const guides = {};
const articles = {};

function add(english, ar, es) {
  const key = String(english).replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();
  if (text[key]) throw new Error('Duplicate homepage string: ' + key);
  text[key] = { ar, es };
}

function guide(english, ar, es) {
  guides[english] = { ar, es };
}

function article(slug, ar, es) {
  articles[slug] = { ar, es };
}

add('Nano Banana: Cloud API &amp; Local Alternatives', 'نانو بنانا: الواجهة السحابية والبدائل المحلية', 'Nano Banana: API en la nube y alternativas locales');
add(
  'Nano Banana is Google’s hosted Gemini image model with no official offline installer. Pick your route fast: call the hosted API via Python, compare self-hostable open-weight models ( Qwen-Image-Edit-2511 , HiDream-O1-Image , Z-Image Turbo , HunyuanImage 3.0 ), or check live benchmarks.',
  '<strong>نانو بنانا هو نموذج الصور المستضاف من Google ضمن Gemini</strong> دون مثبّت رسمي للعمل دون اتصال. اختر مسارك بسرعة: استدعِ الواجهة السحابية عبر بايثون، أو قارن النماذج مفتوحة الأوزان (' + ltr('Qwen-Image-Edit-2511') + ' و' + ltr('HiDream-O1-Image') + ' و' + ltr('Z-Image Turbo') + ' و' + ltr('HunyuanImage 3.0') + ')، أو راجع الترتيب الأسبوعي.',
  '<strong>Nano Banana es el modelo de imagen de Gemini alojado por Google</strong> sin instalador oficial sin conexión. Elige tu ruta rápido: llama a la API alojada mediante Python, compara modelos autoalojables de pesos abiertos (<strong>Qwen-Image-Edit-2511</strong>, <strong>HiDream-O1-Image</strong>, <strong>Z-Image Turbo</strong>, <strong>HunyuanImage 3.0</strong>) o consulta las comparativas en directo.'
);
add(
  'Looking for a Nano Banana 3 or 2 local model ? That guide installs the Python API client only—use Quickstart to match open models to your GPU or check short answers on the FAQ .',
  'هل تبحث عن <a href="blog/how-to-run-locally.html">نموذج نانو بنانا ' + ltr('3') + ' أو ' + ltr('2') + ' المحلي</a>؟ ذلك الدليل يثبّت عميل بايثون فقط—استخدم <a href="guides/quickstart.html">البداية السريعة</a> لمطابقة النماذج المفتوحة مع بطاقتك أو راجع <a href="faq.html">الأسئلة الشائعة</a>.',
  '¿Buscas un <a href="blog/how-to-run-locally.html">modelo local de Nano Banana 3 o 2</a>? Esa guía instala solo el cliente de Python: usa el <a href="guides/quickstart.html">Inicio rápido</a> para elegir modelo según tu GPU o consulta las respuestas breves en las <a href="faq.html">preguntas frecuentes</a>.'
);
add(
  'Model selection checked December 21, 2026 : Google now recommends Nano Banana 3 for new projects , alongside Nano Banana 2.1 and 2. Newer API versions do not change the cloud/local distinction.',
  'رُوجعت تسمية النموذج في <time datetime="2026-12-21">21 ديسمبر 2026</time>: توصي Google الآن بـ<a href="https://ai.google.dev/gemini-api/docs/image-generation" target="_blank" rel="noopener">نانو بنانا ' + ltr('3') + ' للمشاريع الجديدة</a> إلى جانب نانو بنانا ' + ltr('2.1') + ' و' + ltr('2') + '. الإصدارات الأحدث في الواجهة لا تغيّر الفرق بين السحابة والتشغيل المحلي.',
  'La selección de modelo se revisó el <time datetime="2026-12-21">21 de diciembre de 2026</time>: Google recomienda ahora <a href="https://ai.google.dev/gemini-api/docs/image-generation" target="_blank" rel="noopener">Nano Banana 3 para proyectos nuevos</a>, junto con Nano Banana 2.1 y 2. Las versiones más recientes de la API no cambian la distinción entre nube y local.'
);
add(
  'Open Quickstart See Benchmarks Python API Guide',
  '<a class="btn" style="background:#52b788;color:#001428" href="guides/quickstart.html" data-track="quickstart_cta">افتح البداية السريعة</a><a class="btn" href="benchmarks/index.html">عرض المقارنات</a><a class="btn" href="blog/how-to-run-locally.html">دليل عميل Python</a>',
  '<a class="btn" style="background:#52b788;color:#001428" href="guides/quickstart.html" data-track="quickstart_cta">Abrir el inicio rápido</a><a class="btn" href="benchmarks/index.html">Ver comparativas</a><a class="btn" href="blog/how-to-run-locally.html">Guía de la API Python</a>'
);
add('Try Nano Banana in LMArena', 'جرّب نانو بنانا في ' + ltr('LMArena'), 'Prueba Nano Banana en LMArena');
add('Validate text\u2011guided image editing in minutes. Try real prompts and compare outputs.', 'تحقق خلال دقائق من تحرير الصور بتوجيه نصي. جرّب أوامر حقيقية وقارن النتائج.', 'Comprueba en minutos la edición de imágenes guiada por texto. Prueba indicaciones reales y compara los resultados.');
add(
  'Open LMArena →',
  '<a class="btn blue" href="https://lmarena.ai/?chat-modality=image" target="_blank" rel="noopener" data-track="lmarena_cta">افتح ' + ltr('LMArena') + '</a>',
  '<a class="btn blue" href="https://lmarena.ai/?chat-modality=image" target="_blank" rel="noopener" data-track="lmarena_cta">Abrir LMArena →</a>'
);
add('Choose a Local or Cloud Route', 'اختر مساراً محلياً أو سحابياً', 'Elige una ruta local o en la nube');
add(
  'Need full hardware trade-offs? Read cloud APIs versus local image models , the local generator guide , or the cloud GPU planning guide .',
  'هل تحتاج لمقارنة العتاد الكاملة؟ اقرأ <a href="blog/cloud-api-versus-local-ai-image-models.html">واجهات السحابة مقابل النماذج المحلية</a>، أو <a href="guides/local-ai-image-generator.html">دليل مولّد الصور المحلي</a>، أو <a href="guides/cloud-deployment.html">دليل تخطيط بطاقات GPU السحابية</a>.',
  '¿Necesitas ver todas las diferencias de hardware? Lee <a href="blog/cloud-api-versus-local-ai-image-models.html">API en la nube frente a modelos locales</a>, la <a href="guides/local-ai-image-generator.html">guía del generador local</a> o la <a href="guides/cloud-deployment.html">guía de despliegue en GPU en la nube</a>.'
);
add('Can you download Nano Banana?', 'هل يمكنك تنزيل نانو بنانا؟', '¿Se puede descargar Nano Banana?');
add(
  "No. Nano Banana is Google's hosted Gemini image model. There are no downloadable model weights, no official desktop app or .exe, and it cannot run offline.",
  '<strong>لا.</strong> نانو بنانا هو نموذج الصور المستضاف من Google ضمن Gemini. لا توجد أوزان قابلة للتنزيل، ولا تطبيق رسمي لسطح المكتب أو ملف ' + ltr('exe') + '، ولا يمكن تشغيله دون اتصال.',
  '<strong>No.</strong> Nano Banana es el modelo de imagen de Gemini alojado por Google. No hay pesos descargables, ni aplicación oficial de escritorio ni un .exe, y no puede ejecutarse sin conexión.'
);
add(
  'You can use it in the Gemini app or on the web, in Google AI Studio , or call the Gemini API from a local client or script. The quickstart is the getting-started path, and the local guide covers that API client. You can also download the images you generate. Those steps still need a network connection, because the model stays in Google\'s cloud.',
  'يمكنك استخدامه في تطبيق Gemini أو على الويب، أو في <a href="https://aistudio.google.com/" target="_blank" rel="noopener">Google AI Studio</a>، أو استدعاء واجهة Gemini من عميل أو سكربت محلي. <a href="guides/quickstart.html">البداية السريعة</a> هي مسار الانطلاق، و<a href="blog/how-to-run-locally.html">الدليل المحلي</a> يشرح عميل الواجهة هذا. يمكنك أيضاً تنزيل الصور التي تولّدها. هذه الخطوات تظل بحاجة إلى شبكة، لأن النموذج يبقى في سحابة Google.',
  'Puedes usarlo en la app de Gemini o en la web, en <a href="https://aistudio.google.com/" target="_blank" rel="noopener">Google AI Studio</a>, o llamar a la API de Gemini desde un cliente o script local. El <a href="guides/quickstart.html">inicio rápido</a> es el camino para empezar, y la <a href="blog/how-to-run-locally.html">guía local</a> cubre ese cliente de la API. También puedes descargar las imágenes que generes. Esos pasos siguen necesitando conexión, porque el modelo permanece en la nube de Google.'
);
add(
  'If you need weights that actually run on your own machine, choose a separate open-weight image model . That is not a Nano Banana download.',
  'إذا كنت تحتاج أوزاناً تعمل فعلاً على جهازك، <a href="guides/quickstart.html#installation-guides">اختر نموذج صور منفصلاً بأوزان مفتوحة</a>. ذلك ليس تنزيلاً لنانو بنانا.',
  'Si necesitas pesos que se ejecuten de verdad en tu máquina, <a href="guides/quickstart.html#installation-guides">elige un modelo de imagen distinto de pesos abiertos</a>. Eso no es una descarga de Nano Banana.'
);
add('Local Models & Nano Banana 2', 'النماذج المحلية ونانو بنانا ' + ltr('2'), 'Modelos locales y Nano Banana 2');
add(
  'Nano Banana is a cloud image generation and editing route. This site separately covers self-hosted alternatives and links to their official weights, licenses, and setup instructions. Compare the routes without confusing a local API client with a locally running model.',
  'نانو بنانا مسار سحابي لتوليد الصور وتحريرها. يغطي هذا الموقع، على حدة، البدائل التي تستضيفها بنفسك، ويربط أوزانها الرسمية وتراخيصها وتعليمات إعدادها. قارن المسارين من دون الخلط بين عميل واجهة محلي ونموذج يعمل محلياً.',
  'Nano Banana es una ruta en la nube para generar y editar imágenes. Este sitio trata aparte las alternativas autoalojadas y enlaza sus pesos oficiales, licencias e instrucciones de instalación. Compara las rutas sin confundir un cliente local de la API con un modelo que se ejecuta en local.'
);
add('Benchmarks & Evidence', 'المقارنات والأدلة', 'Comparativas y evidencia');
add(
  'Our first-party comparisons publish inputs and settings where they are available. The broader leaderboard is a dated snapshot from Artificial Analysis and is labeled as third-party data. Treat model rankings as changing evidence, not permanent product claims.',
  'مقارناتنا المباشرة تنشر المدخلات والإعدادات حين تكون متاحة. لوحة الترتيب الأوسع لقطة مؤرخة من ' + ltr('Artificial Analysis') + '، وموسومة كبيانات طرف ثالث. عامل ترتيب النماذج كدليل يتغيّر، لا كادعاءات ثابتة عن المنتج.',
  'Nuestras comparaciones propias publican las entradas y los ajustes cuando están disponibles. La clasificación más amplia es una instantánea fechada de Artificial Analysis y está marcada como datos de terceros. Trata los rankings como evidencia que cambia, no como afirmaciones permanentes del producto.'
);
add(
  'Inspect a disclosed editing example or learn how to interpret image-model Elo scores .',
  '<a href="benchmarks/portrait-editing.html">راجع مثالاً مكشوفاً للتحرير</a> أو تعرّف إلى <a href="blog/ai-image-model-benchmark-elo-explained.html">كيف تقرأ درجات ' + ltr('Elo') + ' لنماذج الصور</a>.',
  '<a href="benchmarks/portrait-editing.html">Revisa un ejemplo de edición con datos publicados</a> o aprende <a href="blog/ai-image-model-benchmark-elo-explained.html">cómo interpretar las puntuaciones Elo de modelos de imagen</a>.'
);
add('Why use this guide', 'لماذا هذا الدليل', 'Por qué usar esta guía');
add('Spatially Targeted Edits', 'تحرير موجّه داخل الصورة', 'Ediciones localizadas en la imagen');
add(
  'Use text and image inputs to request changes such as background replacement or object removal. \u201cTargeted\u201d describes the edit area; it does not mean the Google model runs on-device.',
  'استخدم النص والصورة لطلب تغييرات مثل استبدال الخلفية أو إزالة عنصر. «موجّه» يصف منطقة التعديل، ولا يعني أن نموذج Google يعمل على الجهاز.',
  'Usa texto e imagen para pedir cambios como sustituir el fondo o quitar un objeto. «Localizada» describe la zona del retoque; no significa que el modelo de Google se ejecute en el dispositivo.'
);
add('Character Consistency', 'ثبات الشخصية', 'Consistencia del personaje');
add(
  'Inspect character consistency and scene preservation with disclosed inputs and prompts. Treat outputs without complete run metadata as examples, not rankings.',
  'راجع <strong>ثبات الشخصية</strong> و<strong>حفظ المشهد</strong> مع مدخلات وأوامر مكشوفة. عامل النتائج التي بلا بيانات تشغيل كاملة كأمثلة، لا كترتيب.',
  'Revisa la <strong>consistencia del personaje</strong> y la <strong>conservación de la escena</strong> con entradas e indicaciones publicadas. Trata las salidas sin metadatos completos de la ejecución como ejemplos, no como un ranking.'
);
add('Evidence Disclosure', 'الإفصاح عن الدليل', 'Divulgación de la evidencia');
add(
  'We publish inputs and settings that were actually retained, and explicitly identify missing model versions, parameters, masks, or selection records.',
  'ننشر المدخلات والإعدادات التي احتُفظ بها فعلاً، ونسمّي صراحة ما ينقص من إصدارات النموذج أو المعاملات أو الأقنعة أو سجلات الاختيار.',
  'Publicamos las entradas y los ajustes que sí se conservaron, e identificamos de forma explícita las versiones del modelo, los parámetros, las máscaras o los registros de selección que faltan.'
);
add('Choose the Correct Route', 'اختر المسار الصحيح', 'Elige la ruta correcta');
add(
  "Use a lightweight Python client for Google's cloud model, or follow an official repository for true offline inference. Hardware needs vary dramatically by open model.",
  'استخدم عميل بايثون خفيفاً لنموذج Google السحابي، أو اتبع مستودعاً رسمياً للاستدلال دون اتصال فعلاً. حاجة العتاد تختلف كثيراً بين النماذج المفتوحة.',
  'Usa un cliente ligero de Python para el modelo en la nube de Google, o sigue un repositorio oficial para una inferencia realmente sin conexión. Las necesidades de hardware cambian mucho según el modelo abierto.'
);
add('Real\u2011world use cases', 'استخدامات عملية', 'Usos reales');
add('Social profile updates', 'تحديث صور الحساب', 'Actualizar fotos de perfil');
add('Request outfit, background, or lighting changes, then check identity details across multiple outputs.', 'اطلب تغيير الملابس أو الخلفية أو الإضاءة، ثم راجع تفاصيل الهوية عبر عدة نتائج.', 'Pide cambios de ropa, fondo o iluminación y revisa los detalles de identidad en varias salidas.');
add('Product photography', 'تصوير المنتجات', 'Fotografía de producto');
add('Test background replacement, props, and targeted retouching while reviewing product shape, labels, and lighting.', 'جرّب استبدال الخلفية والإكسسوارات والرتوش الموضعية، وراجع شكل المنتج والملصقات والإضاءة.', 'Prueba el cambio de fondo, los accesorios y el retoque localizado, y revisa la forma del producto, las etiquetas y la luz.');
add('Marketing creatives', 'مواد تسويقية', 'Piezas de marketing');
add('Iterate banners and posters, then verify subject pose, typography, trademarks, and visual artifacts.', 'كرّر اللافتات والملصقات، ثم تحقق من وضعية العنصر والخط والعلامات التجارية والعيوب البصرية.', 'Itera banners y carteles, y comprueba la pose, la tipografía, las marcas y los artefactos visuales.');
add('Content creation', 'صناعة المحتوى', 'Creación de contenido');
add('Draft visual variants for blogs and social media while keeping a human quality and rights check in the workflow.', 'أعدد نسخاً بصرية للمدونات والشبكات، وأبقِ مراجعة بشرية للجودة والحقوق داخل سير العمل.', 'Prepara variantes visuales para blogs y redes, y mantén en el flujo una revisión humana de calidad y de derechos.');
add('How We Handle Evidence', 'كيف نتعامل مع الأدلة', 'Cómo tratamos la evidencia');
add('Primary sources first', 'المصادر الأولية أولاً', 'Primero las fuentes primarias');
add('Model identity, licensing, release status, and setup commands should link to the provider\'s documentation, repository, or model card.', 'هوية النموذج والترخيص وحالة الإصدار وأوامر الإعداد ينبغي أن تربط بوثائق الجهة أو مستودعها أو بطاقة النموذج.', 'La identidad del modelo, la licencia, el estado de publicación y los comandos de instalación deben enlazar a la documentación, el repositorio o la ficha del proveedor.');
add('Dated measurements', 'قياسات مؤرخة', 'Mediciones fechadas');
add('Rankings, pricing, and availability change. We date snapshots and avoid presenting volatile values as permanent facts.', 'الترتيب والسعر والتوفر تتغيّر. نؤرخ اللقطات، ونتجنب عرض القيم المتقلبة كحقائق دائمة.', 'Los rankings, los precios y la disponibilidad cambian. Fechamos las instantáneas y evitamos presentar valores volátiles como hechos permanentes.');
add('No invented testimonials', 'لا شهادات مختلقة', 'Sin testimonios inventados');
add('We publish attributable user feedback or reproducible tests\u2014not anonymous marketing quotes presented as customer evidence.', 'ننشر ملاحظات مستخدمين منسوبة أو اختبارات قابلة للإعادة، لا اقتباسات تسويقية مجهولة تُعرض كدليل من العملاء.', 'Publicamos comentarios de usuarios atribuibles o pruebas reproducibles, no citas anónimas de marketing presentadas como evidencia de clientes.');
add('Share', 'مشاركة', 'Compartir');
add('If this site helps you, share it with friends.', 'إذا أفادك هذا الموقع، شاركه.', 'Si este sitio te sirve, compártelo.');
add('Product', 'المنتج', 'Producto');
add('Resources', 'مصادر', 'Recursos');
add('Legal', 'قانوني', 'Legal');
add('Connect', 'تواصل', 'Contacto');
add(
  '© Nano Banana \u2014 English\u2011first, static\u2011first. nano-banana.live',
  '© <span id="y"></span> Nano Banana — الإنجليزية أولاً، وصفحات ثابتة. <a href="https://www.nano-banana.live/ar/" target="_blank" rel="noopener">nano-banana.live</a>',
  '© <span id="y"></span> Nano Banana — primero en inglés, y estático. <a href="https://www.nano-banana.live/es/" target="_blank" rel="noopener">nano-banana.live</a>'
);
add('Benchmarks', 'المقارنات', 'Comparativas');
add('Prompts', 'الأوامر', 'Indicaciones');
add('Quickstart', 'البداية السريعة', 'Inicio rápido');
add('FAQ', 'الأسئلة', 'Preguntas');
add('About', 'عن الموقع', 'Acerca de');
add('Blog', 'المدونة', 'Blog');
add('Try demo', 'جرّب العرض', 'Probar la demo');
add('Cloud vs local', 'السحابة والمحلي', 'Nube o local');
add('Download', 'التنزيل', 'Descarga');
add('Model basics', 'أساسيات النموذج', 'Datos del modelo');
add('Why it matters', 'لماذا يهم', 'Por qué importa');
add('Use cases', 'حالات الاستخدام', 'Usos');
add('Sources', 'المصادر', 'Fuentes');
add('Guides by task', 'أدلة حسب المهمة', 'Guías por tarea');
add('Your requirement', 'مطلبك', 'Tu requisito');
add('Where inference runs', 'أين يعمل الاستدلال', 'Dónde corre la inferencia');
add('Next step', 'الخطوة التالية', 'Siguiente paso');
add('Use Nano Banana without a local GPU', 'استخدام نانو بنانا دون بطاقة رسوم محلية', 'Usar Nano Banana sin una GPU local');
add("Google's cloud; your computer runs the API client", 'سحابة Google، وجهازك يشغّل عميل الواجهة', 'La nube de Google; tu ordenador ejecuta el cliente de la API');
add('Set up the Python client', 'إعداد عميل بايثون', 'Configurar el cliente de Python');
add('Keep inference on your own hardware', 'إبقاء الاستدلال على عتادك', 'Mantener la inferencia en tu propio hardware');
add('A separate open-weight model on your machine', 'نموذج منفصل بأوزان مفتوحة على جهازك', 'Un modelo distinto de pesos abiertos en tu máquina');
add('Match open models to your GPU', 'طابق النماذج المفتوحة مع بطاقتك', 'Elige modelos abiertos para tu GPU');
add('Run open weights without owning suitable GPUs', 'تشغيل أوزان مفتوحة دون امتلاك بطاقات رسوم مناسبة', 'Ejecutar pesos abiertos sin tener GPUs adecuadas');
add('A rented machine, not your local computer', 'جهاز مستأجر، وليس حاسوبك المحلي', 'Una máquina alquilada, no tu ordenador local');
add('Compare RunPod and cloud GPU options', 'قارن خيارات RunPod والبطاقات السحابية', 'Comparar RunPod y opciones de GPU en la nube');
add('Share on X', 'شارك على X', 'Compartir en X');
add('Share on LinkedIn', 'شارك على LinkedIn', 'Compartir en LinkedIn');
add('Prompt Recipes', 'وصفات الأوامر', 'Recetas de indicaciones');
add('Quickstart Guide', 'دليل البداية السريعة', 'Guía de inicio rápido');
add('Try in LMArena', 'جرّب في LMArena', 'Probar en LMArena');
add('Privacy Policy', 'سياسة الخصوصية', 'Política de privacidad');
add('Terms of Service', 'شروط الخدمة', 'Condiciones del servicio');
add('AI image editor', 'محرّر صور بالذكاء الاصطناعي', 'Editor de imágenes con IA');
add('open-weight alternatives', 'بدائل بأوزان مفتوحة', 'Alternativas de pesos abiertos');
add('photo editing AI', 'تحرير الصور بالذكاء الاصطناعي', 'IA de edición fotográfica');
add('background replacement', 'استبدال الخلفية', 'Sustitución de fondo');
add('character consistency', 'ثبات الشخصية', 'Consistencia del personaje');
add('Cloud API', 'واجهة سحابية', 'API en la nube');
add('Nano Banana 2', 'نانو بنانا ' + ltr('2'), 'Nano Banana 2');
add('Evidence', 'الأدلة', 'Evidencia');
add('known and missing data labeled', 'البيانات المعروفة والناقصة موسومة', 'los datos conocidos y los que faltan están señalados');
add('Copy\u2011ready', 'جاهزة للنسخ', 'Listas para copiar');
add('prompt recipes', 'وصفات الأوامر', 'recetas de indicaciones');
add('Click anywhere to close · Esc', 'انقر في أي مكان للإغلاق · Esc', 'Clic en cualquier punto para cerrar · Esc');
add('Cloud API and troubleshooting', 'الواجهة السحابية ومعالجة الأعطال', 'API en la nube y resolución de problemas');
add('Offline models and hardware', 'النماذج دون اتصال والعتاد', 'Modelos sin conexión y hardware');
add('Cloud GPUs and deployment choices', 'بطاقات الرسوم السحابية وخيارات النشر', 'GPU en la nube y opciones de despliegue');

guide('Local AI image generator guide', 'دليل مولّد الصور بالذكاء الاصطناعي المحلي', 'Guía del generador local de imágenes con IA');
guide('HiDream-O1-Image installation guide', 'دليل تثبيت HiDream-O1-Image', 'Guía de instalación de HiDream-O1-Image');
guide('Z-Image model guide', 'دليل نموذج Z-Image', 'Guía del modelo Z-Image');
guide('Run MiniMax H3 locally', 'تشغيل MiniMax H3 محلياً', 'Ejecutar MiniMax H3 en local');
guide('First and last frame video', 'فيديو الإطار الأول والأخير', 'Vídeo del primer y último fotograma');
guide('VRAM &amp; Cloud GPU Cost Calculator', 'حاسبة ذاكرة VRAM وتكلفة GPU السحابية', 'Calculadora de VRAM y coste de GPU en la nube');

article('batch-ai-image-editing-workflow-creators', 'سير عمل لتحرير الصور دفعة واحدة: دليل بايثون عملي', 'Flujo de edición de imágenes por lotes: una guía práctica de Python');
article('gemini-image-api-privacy-cloud-processing', 'خصوصية واجهة صور Gemini والمعالجة السحابية', 'Privacidad de la API de imágenes de Gemini y el procesamiento en la nube');
article('gemini-image-api-403-quota-model-errors', 'سير تحرير الصور: إصلاح أخطاء 403 و429 في واجهة صور Gemini', 'Flujo de edición de imágenes: corregir los errores 403 y 429 de la API de imágenes de Gemini');
article('open-weights-versus-open-source-image-models', 'الأوزان المفتوحة مقابل المصدر المفتوح: اختيار نموذج صور محلي', 'Pesos abiertos frente a código abierto: elegir un modelo local de imágenes');
article('install-local-ai-image-model-diffusers', 'كيف تثبّت نموذج صور محلياً باستخدام Diffusers', 'Cómo instalar un modelo local de imágenes con Diffusers');
article('flux-hunyuanimage-qwen-image-comparison', 'مقارنة نماذج الصور المحلية: الذاكرة والسرعة والترخيص', 'Comparación de modelos locales de imagen: VRAM, velocidad y licencia');
article('stop-cloud-gpu-avoid-charges', 'كيف توقف بطاقة رسوم سحابية لتوليد الصور وتتجنب الرسوم', 'Cómo detener una GPU en la nube para generar imágenes y evitar cargos');
article('local-gpu-versus-api-cost-image-editing', 'بطاقة رسوم سحابية لتوليد الصور: كلفة المحلي مقابل الواجهة', 'GPU en la nube para generar imágenes: coste local frente a la API');
article('cloud-gpu-security-checklist-ai-images', 'بطاقة رسوم سحابية لتوليد الصور: قائمة أمان', 'GPU en la nube para generar imágenes: lista de seguridad');
article('how-to-run-locally', 'نانو بنانا 3 و2: دليل تثبيت عميل الواجهة', 'Nano Banana 3 y 2: guía para instalar el cliente de la API');
article('run-without-gpu', 'تشغيل نماذج الصور دون امتلاك بطاقة رسوم', 'Ejecutar modelos de imagen sin tener una GPU');
article('hardware-requirements', 'هل يشغّله جهازك؟ حقائق العتاد', '¿Lo ejecuta tu PC? Datos reales de hardware');
article('troubleshooting-install', 'معالجة أعطال التثبيت', 'Resolver problemas de instalación');
article('top-prompt-recipes', 'خمس وصفات لنانو بنانا', 'Cinco recetas de Nano Banana');
article('nano-banana-api-image-editing-python', 'تحرير الصور بنانو بنانا 2 في بايثون', 'Editar imágenes con Nano Banana 2 en Python');
article('hunyuanimage-local-deployment-requirements', 'متطلبات عتاد HunyuanImage 3.0', 'Requisitos de hardware de HunyuanImage 3.0');
article('qwen-image-local-image-editing-guide', 'تشغيل Qwen-Image-Edit-2511 محلياً باستخدام Diffusers', 'Ejecutar Qwen-Image-Edit-2511 en local con Diffusers');
article('cloud-api-versus-local-ai-image-models', 'الواجهة السحابية مقابل نماذج الصور المحلية: دليل عملي', 'API en la nube frente a modelos locales de imagen: guía práctica');
article('ai-image-model-benchmark-elo-explained', 'شرح درجات Elo في مقارنات نماذج الصور', 'Qué significa el Elo en las comparativas de modelos de imagen');
article('gemini-image-editing-api-input-image-workflow', 'واجهة صور Gemini: سير إرسال الصورة للتحرير', 'API de imágenes de Gemini: flujo de la imagen de entrada');
article('gemini-image-api-environment-variables-windows', 'واجهة صور Gemini: متغيرات البيئة في ويندوز', 'API de imágenes de Gemini: variables de entorno en Windows');
article('gemini-image-api-aspect-ratio-resolution', 'واجهة صور Gemini: نسبة الأبعاد ودقة 4K', 'API de imágenes de Gemini: relación de aspecto y resolución 4K');
article('hunyuanimage-versus-qwen-image-local-editing', 'HunyuanImage مقابل Qwen Image: اختيار نموذج صور محلي', 'HunyuanImage frente a Qwen Image: elegir un modelo local de imágenes');
article('local-ai-image-model-vram-requirements', 'كم ذاكرة رسوم يحتاج نموذج الصور المحلي؟ HunyuanImage وQwen', 'Cuánta VRAM necesita un modelo local de imágenes: HunyuanImage y Qwen');
article('runpod-gpu-choice-ai-image-models', 'أسعار بطاقات RunPod: اختيار بطاقة سحابية لتوليد الصور', 'Precios de GPU en RunPod: elegir una GPU en la nube para generar imágenes');
article('runpod-versus-vastai-image-generation', 'RunPod مقابل Vast.ai: اختيار بطاقة سحابية لتوليد الصور', 'RunPod frente a Vast.ai: elegir una GPU en la nube para generar imágenes');
article('rent-gpu-for-one-ai-image-project', 'استئجار بطاقة رسوم سحابية لمشروع صور: الإعداد والاعتمادية', 'Alquilar una GPU en la nube para un proyecto de imágenes: instalación y fiabilidad');
article('prompt-structure-precise-ai-image-editing', 'أوامر تحرير الصور: بنية من أربع عبارات', 'Indicaciones para editar imágenes: una estructura de cuatro partes');
article('preserve-identity-lighting-ai-image-edits', 'أوامر تحرير الصور: الحفاظ على الهوية والإضاءة', 'Indicaciones para editar imágenes: conservar identidad e iluminación');
article('ai-image-prompt-recipes-background-replacement', 'أوامر تحرير الصور لاستبدال الخلفية', 'Indicaciones para sustituir el fondo con edición de imágenes');
article('ai-image-editing-prompts-text-logos', 'أوامر تحرير الصور لتغيير النص والشعارات', 'Indicaciones para cambiar texto y logotipos en imágenes');
article('fix-misspelled-text-ai-images', 'أوامر تحرير الصور: تصحيح النص والشعارات', 'Indicaciones para corregir texto y logotipos mal escritos');
article('how-artificial-analysis-image-rankings-work', 'كيف تعمل مقارنة نماذج الصور: Elo وهامش الثقة', 'Cómo funciona una comparativa de modelos de imagen: Elo e intervalo');
article('elo-score-versus-image-quality-benchmark', 'مقارنة نماذج الصور: درجة Elo مقابل جودة الصورة', 'Comparativa de modelos de imagen: Elo frente a la calidad');
article('read-confidence-intervals-ai-leaderboards', 'كيف تقرأ هامش الثقة في مقارنات نماذج الصور', 'Cómo leer los intervalos de confianza en las comparativas de modelos de imagen');
article('image-model-price-per-1000-images-explained', 'مقارنة نماذج الصور: سعر السحابة لكل ألف صورة', 'Comparativa de modelos de imagen: precio en la nube por cada 1000 imágenes');
article('fix-python-package-api-proxy-errors-image-models', 'إصلاح أخطاء حزم بايثون ووكيل الواجهة لنماذج الصور', 'Corregir errores de paquetes de Python y del proxy de la API en modelos de imagen');
article('image-model-output-file-formats-color-profiles', 'صيغ ملفات الإخراج وملفات الألوان لنماذج الصور', 'Formatos de archivo y perfiles de color en la salida de los modelos de imagen');
article('ai-image-editing-workflow-product-photography', 'سير تحرير الصور لتصوير المنتجات', 'Flujo de edición de imágenes para fotografía de producto');
article('ai-image-editing-workflow-social-media-assets', 'سير تحرير الصور لمواد الشبكات', 'Flujo de edición de imágenes para piezas de redes sociales');
article('when-to-use-ai-image-api-instead-of-local-model', 'متى تستخدم واجهة صور بدل نموذج محلي', 'Cuándo usar una API de imágenes en lugar de un modelo local');
article('nano-banana-local-vs-self-hosted-open-models', 'هل يمكنك تشغيل Nano Banana كنموذج صور محلي بالذكاء الاصطناعي؟', '¿Se puede ejecutar Nano Banana como modelo local de imágenes con IA?');
article('nano-banana-2-pro-offline-alternatives', 'Nano Banana 2 محلياً؟ بدائل مفتوحة الأوزان وإعدادها', '¿Nano Banana 2 en local? Alternativas de pesos abiertos y configuración');
article('minimax-h3-8gb-vram-requirements', 'هل يعمل MiniMax H3 محلياً مع 8GB VRAM و16GB RAM؟', '¿Puede ejecutarse MiniMax H3 en local con 8 GB de VRAM y 16 GB de RAM?');
article('rent-cloud-gpu-for-stable-diffusion-comfyui', 'كيف تستأجر GPU سحابية لـ Stable Diffusion وComfyUI', 'Cómo alquilar una GPU en la nube para Stable Diffusion y ComfyUI');
article('unofficial-nano-banana-exe-apk-download-risks', 'تنزيل Nano Banana للكمبيوتر: الإعداد ومخاطر المثبّتات غير الرسمية', 'Descargar Nano Banana para PC: configuración y riesgos de instaladores no oficiales');

article('nano-banana-3-local-open-weight-alternatives', 'Nano Banana 3 محليًا: هل يمكنك تشغيله دون اتصال؟', 'Nano Banana 3 local: ¿puedes ejecutarlo sin conexión?');

article('nano-banana-3-download-pc-api-setup', 'تنزيل Nano Banana 3 للـ PC وإعداد Gemini API', 'Descarga de Nano Banana 3 para PC y configuración de Gemini API');

article('nano-banana-3-vs-qwen-image-edit-local', 'Nano Banana 3 مقابل Qwen Image Edit: سير عمل محلي أم مستضاف؟', 'Nano Banana 3 vs Qwen Image Edit: ¿flujo de trabajo local o alojado?');

module.exports = {
  meta: {
    ar: {
      title: 'نانو بنانا: الواجهة السحابية، النماذج المفتوحة والمقارنات',
      description: 'نانو بنانا هو نموذج الصور المستضاف من Google دون تنزيل رسمي للعمل دون اتصال. اختر مسارك: واجهة Google السحابية، أو بدائل محلية مفتوحة الأوزان، أو الترتيب الأسبوعي.',
      locale: 'ar_AR',
      breadcrumbAria: 'مسار الصفحة',
      breadcrumbHome: 'الرئيسية بالإنجليزية',
      breadcrumbCurrent: 'نانو بنانا بالعربية',
      shareText: 'نانو بنانا — مقارنات تحرير الصور والبداية السريعة',
    },
    es: {
      title: 'Nano Banana: API en la nube, modelos locales y comparativas',
      description: 'Nano Banana es el modelo de imagen de Gemini alojado por Google sin descarga oficial sin conexión. Elige tu ruta: API en la nube, modelos locales de pesos abiertos o comparativas semanales.',
      locale: 'es_ES',
      breadcrumbAria: 'Ruta de navegación',
      breadcrumbHome: 'Inicio en inglés',
      breadcrumbCurrent: 'Nano Banana en español',
      shareText: 'Nano Banana — comparativas de edición de imágenes e inicio rápido',
    },
  },
  text,
  guides,
  articles,
  attributes: {
    'Quick jump': { ar: 'انتقال سريع', es: 'Salto rápido' },
    'Nano Banana illustration': { ar: 'رسم نانو بنانا', es: 'Ilustración de Nano Banana' },
    'Deployment route comparison': { ar: 'مقارنة مسارات التشغيل', es: 'Comparación de rutas de despliegue' },
    'Image preview': { ar: 'معاينة الصورة', es: 'Vista previa de la imagen' },
    Preview: { ar: 'معاينة', es: 'Vista previa' },
  },
};
