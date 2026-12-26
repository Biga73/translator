import { enPlural, makePack, Params, ruPlural } from './pack'

// Заполняется вместе с экраном: весь видимый текст страницы живёт здесь.
// Название книги, автор, размер, статусы из statusMeta и причины отказа
// приходят из пайплайна — они остаются как есть.
export const library = makePack(
  {
    pageTitle: 'Библиотека',
    pageHint:
      'EPUB, DOCX → любой язык. Локально, без облака: модель, память переводов и отчёты лежат на диске.',
    addBook: 'Добавить книгу',
    bookAdded: (p: Params) => `«${p.title}» добавлена в библиотеку`,
    bookExists: (p: Params) => `«${p.title}» уже в библиотеке — файл тот же`,
    queuedCount: (p: Params) =>
      `В очереди ${p.n} ${ruPlural(p.n, 'книга', 'книги', 'книг')}` +
      (Number(p.skipped) ? `, пропущено ${p.skipped}` : ''),
    queueNothing: 'Ничего не добавлено: {reason}',
    queueReasonBusy: 'книги уже заняты',
    statBooks: 'Книг в библиотеке',
    statWithMemory: '{n} с памятью',
    statTranslated: 'Переведено',
    statTranslatedHint: 'готовые книги в data/output',
    statAttention: 'Требуют внимания',
    statAttentionHint: 'аудит нашёл ошибки',
    statTm: 'Записей в TM',
    statTmHint: 'повторные блоки бесплатны',
    searchPlaceholder: 'Найти книгу или автора…',
    filesLocation: 'все файлы — в data\\input',
    nightQueue: 'Ночная очередь',
    selectedCount: (p: Params) => `выбрано ${p.n} ${ruPlural(p.n, 'книга', 'книги', 'книг')}`,
    pickHint: 'отметьте книги — они переведутся одна за другой без вас',
    skipDone: 'пропустить переведённые',
    selectUntranslated: 'Все непереведённые',
    clearSelection: 'Снять выделение',
    enqueueTooltip:
      'Книги встанут в очередь после текущей: память книги, перевод, аудит и исправление ошибок',
    enqueueBlocked:
      'Нет ни одного профиля модели с GGUF на диске: задайте models в configs/default.yaml',
    enqueueButton: (p: Params) => (Number(p.n) ? `В очередь: ${p.n}` : 'В очередь'),
    emptySearchTitle: 'Ничего не нашлось',
    emptySearchText: 'Попробуйте часть названия или имя автора.',
    emptyLibraryTitle: 'Библиотека пуста',
    emptyLibraryText:
      'Добавьте книгу — файл скопируется в data/input. Дальше: модель, прогон, аудит и точечные правки.',
    authorUnknown: 'Автор не указан',
    // nFmt — число с разделителем разрядов, n — исходное число: форма слова
    // считается по нему, а не по отформатированной строке.
    blocksCount: (p: Params) => `${p.nFmt} ${ruPlural(p.n, 'блок', 'блока', 'блоков')}`,
    chaptersShort: '{n} гл.',
    progressReady: 'перевод готов',
    progressRunning: 'прогресс',
    progressNone: 'ещё не переводилась',
    queuedTooltip: 'Книга уже переводится или ждёт очереди',
    pickTooltip: 'Отметить для ночной очереди',
    addToQueue: 'в очередь',
    auditErrors: (p: Params) => `${p.n} ${ruPlural(p.n, 'ошибка', 'ошибки', 'ошибок')} аудита`,
    auditPassed: 'аудит пройден',
    auditNotRun: 'аудит ещё не запускался',
    auditWarnings: (p: Params) => `${p.n} предупр.`,
    memoryBadge: 'память',
  },
  {
    pageTitle: 'Library',
    pageHint:
      'EPUB, DOCX → any language. Fully local, no cloud: the model, the translation memory and the reports live on disk.',
    addBook: 'Add a book',
    bookAdded: (p: Params) => `${p.title} added to the library`,
    bookExists: (p: Params) => `${p.title} is already in the library — same file`,
    queuedCount: (p: Params) =>
      `${p.n} ${enPlural(p.n, 'book', 'books')} queued` +
      (Number(p.skipped) ? `, ${p.skipped} skipped` : ''),
    queueNothing: 'Nothing added: {reason}',
    queueReasonBusy: 'the books are already busy',
    statBooks: 'Books in library',
    statWithMemory: '{n} with memory',
    statTranslated: 'Translated',
    statTranslatedHint: 'finished books in data/output',
    statAttention: 'Needs attention',
    statAttentionHint: 'the audit found errors',
    statTm: 'TM records',
    statTmHint: 'repeated blocks cost nothing',
    searchPlaceholder: 'Find a book or an author…',
    filesLocation: 'all files live in data\\input',
    nightQueue: 'Overnight queue',
    selectedCount: (p: Params) => `${p.n} ${enPlural(p.n, 'book', 'books')} selected`,
    pickHint: 'tick the books — they translate one after another without you',
    skipDone: 'skip translated',
    selectUntranslated: 'All untranslated',
    clearSelection: 'Clear selection',
    enqueueTooltip:
      'Books line up after the current one: book memory, translation, audit and error repair',
    enqueueBlocked:
      'No model profile has a GGUF file on disk: define models in configs/default.yaml',
    enqueueButton: (p: Params) => (Number(p.n) ? `Add to queue: ${p.n}` : 'Add to queue'),
    emptySearchTitle: 'Nothing found',
    emptySearchText: 'Try part of a title or an author name.',
    emptyLibraryTitle: 'The library is empty',
    emptyLibraryText:
      'Add a book — the file is copied to data/input. Then: model, run, audit and targeted repairs.',
    authorUnknown: 'Author not set',
    blocksCount: (p: Params) => `${p.nFmt} ${enPlural(p.n, 'block', 'blocks')}`,
    chaptersShort: '{n} ch.',
    progressReady: 'translation ready',
    progressRunning: 'in progress',
    progressNone: 'not translated yet',
    queuedTooltip: 'This book is already translating or waiting in the queue',
    pickTooltip: 'Tick for the overnight queue',
    addToQueue: 'Add',
    auditErrors: (p: Params) => `${p.n} ${enPlural(p.n, 'audit error', 'audit errors')}`,
    auditPassed: 'audit passed',
    auditNotRun: 'audit not run yet',
    auditWarnings: (p: Params) => `${p.n} ${enPlural(p.n, 'warning', 'warnings')}`,
    memoryBadge: 'memory',
  },
)
