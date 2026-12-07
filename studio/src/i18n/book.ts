import { enPlural, makePack, Params, ruPlural } from './pack'

// Заполняется вместе с экраном: весь видимый текст страницы живёт здесь.
// Названия книг и файлов, заголовки глав, коды языков, строки журнала задачи,
// progress.stage и job.error приходят из пайплайна и здесь не переводятся.
export const book = makePack(
  {
    // вкладки и переходы
    tabQuality: 'Качество',
    breadcrumbLibrary: 'Библиотека',
    backToLibrary: 'В библиотеку',

    // шапка книги: плашки и кнопки
    pillMemory: 'память книги',
    pillMemoryPending: 'память соберётся при переводе',
    pillModelBusy: 'модель занята другой книгой',
    authorUnknown: 'Автор не указан',
    folder: 'Папка',
    openBook: 'Открыть книгу',
    auditButton: 'Проверить',
    titleOpenFolder: 'Открыть папку с файлами',
    hintQueueTranslate: 'Модель занята другой книгой — эта подождёт в очереди',
    hintFullRun: 'Один прогон: память книги, перевод, аудит и исправление ошибок',
    stageCollectMemory: 'Собираю память',
    stageTranslating: 'Перевожу',
    queueForTranslate: 'В очередь на перевод',
    continueTranslate: 'Продолжить перевод',
    translateButton: 'Перевести',

    // метрики и подвал карточки
    metaChapters: 'Глав',
    metaBlocks: 'Блоков',
    metaMemory: 'В памяти переводов',
    metaFile: 'Файл',
    hintBlocks: (p: Params) => `${p.n} ${ruPlural(p.n, 'блок', 'блока', 'блоков')}`,
    coverageLabel: 'Покрытие переводом',
    outputLine: 'перевод {size} · {time}',
    auditSummary: (p: Params) =>
      `аудит: ${p.errors} ${ruPlural(p.errors, 'ошибка', 'ошибки', 'ошибок')} · ${p.warnings} ${ruPlural(
        p.warnings,
        'предупреждение',
        'предупреждения',
        'предупреждений',
      )}`,
    firstRunMemoryHint:
      'Первый прогон начнётся с памяти книги: имена, термины и стиль задаются один раз на всю книгу.',
    memoryOffHint: 'Память книги выключена в параметрах — имена и термины могут расходиться между главами.',
    noTranslationYet: 'Перевод ещё не создан. Запустите прогон — модель и память книги готовы.',
    memoryCounts: (p: Params) =>
      `${p.names} ${ruPlural(p.names, 'имя', 'имени', 'имён')} · ${p.terms} ${ruPlural(p.terms, 'термин', 'термина', 'терминов')}`,

    // строка состояния задачи под вкладками
    kindTranslate: 'перевод',
    kindAudit: 'аудит',
    kindFix: 'правка',
    kindMemory: 'память',

    // уведомления
    toastTranslateDoneErrors: (p: Params) => `Перевод завершён: ошибок ${p.before} → ${p.after}`,
    toastFixDoneErrors: (p: Params) => `Правка завершена: ошибок ${p.before} → ${p.after}`,
    toastChangedBlocks: (p: Params) =>
      `, изменилось ${p.changed} из ${p.blocks} ${ruPlural(p.blocks, 'блок', 'блока', 'блоков')}`,
    toastTranslateSaved: 'Перевод завершён — файл сохранён',
    toastAuditDone: 'Аудит завершён',
    toastFixDone: 'Точечная правка завершена',
    toastMemoryUpdated: 'Память книги обновлена',
    toastJobFailed: 'Задача завершилась ошибкой',
    errSameLanguages: 'Выберите разные языки источника и перевода',
    infoQueued: 'Книга в очереди: начнётся, когда модель освободится',
    infoMemoryThenTranslate: 'Этап 1 — память книги, затем перевод',
    infoTranslateStarted: 'Перевод запущен',
    infoAuditStarted: 'Аудит запущен',
    infoFixDryStarted: 'Пробная правка запущена',
    infoFixStarted: 'Точечная правка запущена',
    infoMemoryStarted: 'Построение памяти запущено — это может занять время',
    warnStoppingAfterChunk: 'Останавливаю после текущего чанка',
  },
  {
    tabQuality: 'Quality',
    breadcrumbLibrary: 'Library',
    backToLibrary: 'Back to library',

    pillMemory: 'book memory',
    pillMemoryPending: 'memory is built while translating',
    pillModelBusy: 'model busy with another book',
    authorUnknown: 'Author not specified',
    folder: 'Folder',
    openBook: 'Open book',
    auditButton: 'Audit',
    titleOpenFolder: 'Open the folder with these files',
    hintQueueTranslate: 'The model is busy with another book — this one waits in the queue',
    hintFullRun: 'One run: book memory, translation, audit and error repair',
    stageCollectMemory: 'Building memory',
    stageTranslating: 'Translating',
    queueForTranslate: 'Queue translation',
    continueTranslate: 'Resume translation',
    translateButton: 'Translate',

    metaChapters: 'Chapters',
    metaBlocks: 'Blocks',
    metaMemory: 'In translation memory',
    metaFile: 'Source file',
    hintBlocks: (p: Params) => `${p.n} ${enPlural(p.n, 'block', 'blocks')}`,
    coverageLabel: 'Translation coverage',
    outputLine: 'translation {size} · {time}',
    auditSummary: (p: Params) =>
      `audit: ${p.errors} ${enPlural(p.errors, 'error', 'errors')} · ${p.warnings} ${enPlural(p.warnings, 'warning', 'warnings')}`,
    firstRunMemoryHint:
      'The first run starts with book memory: names, terms and style are set once for the whole book.',
    memoryOffHint: 'Book memory is switched off in the settings — names and terms may drift between chapters.',
    noTranslationYet: 'No translation yet. Start a run — the model and the book memory are ready.',
    memoryCounts: (p: Params) =>
      `${p.names} ${enPlural(p.names, 'name', 'names')} · ${p.terms} ${enPlural(p.terms, 'term', 'terms')}`,

    kindTranslate: 'translation',
    kindAudit: 'audit',
    kindFix: 'repair',
    kindMemory: 'memory',

    toastTranslateDoneErrors: (p: Params) => `Translation finished: errors ${p.before} → ${p.after}`,
    toastFixDoneErrors: (p: Params) => `Repair finished: errors ${p.before} → ${p.after}`,
    toastChangedBlocks: (p: Params) => `, ${p.changed} of ${p.blocks} ${enPlural(p.blocks, 'block', 'blocks')} changed`,
    toastTranslateSaved: 'Translation finished — file saved',
    toastAuditDone: 'Audit finished',
    toastFixDone: 'Targeted repair finished',
    toastMemoryUpdated: 'Book memory updated',
    toastJobFailed: 'The job ended with an error',
    errSameLanguages: 'Choose different source and target languages',
    infoQueued: 'Book queued: it starts when the model frees up',
    infoMemoryThenTranslate: 'Stage 1 — book memory, then translation',
    infoTranslateStarted: 'Translation started',
    infoAuditStarted: 'Audit started',
    infoFixDryStarted: 'Dry-run repair started',
    infoFixStarted: 'Targeted repair started',
    infoMemoryStarted: 'Memory build started — this can take a while',
    warnStoppingAfterChunk: 'Stopping after the current chunk',
  },
)
