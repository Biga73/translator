import { makePack } from './pack'

// Словарь общего комплекта (ui.tsx): подписи статусов, стадии задачи и единицы
// измерения. Общие слова (закрыть, из, время…) берутся из common, а не дублируются.
export const kit = makePack(
  {
    // статус книги
    statusTranslated: 'переведена',
    statusAttention: 'нужна правка',
    statusPartial: 'не завершена',
    statusStale: 'перевод устарел',
    statusUntranslated: 'не переведена',
    // статус задачи
    statusQueued: 'ожидает',
    statusRunning: 'выполняется',
    statusStopping: 'останавливается',
    statusDone: 'готово',
    statusCancelled: 'остановлено',
    statusError: 'ошибка',
    // стадия задачи
    stageTranslate: 'перевод',
    stageAudit: 'аудит',
    stageFix: 'правка',
    stageMemory: 'память',
    stageBookMemory: 'память книги',
    // размер файла
    bytesZero: '0 Б',
    bytesKb: '{value} КБ',
    bytesMb: '{value} МБ',
    bytesGb: '{value} ГБ',
    // длительность
    etaHours: '{h} ч {m} мин',
    etaMinutes: '{m} мин {s} с',
    etaSeconds: '{s} с',
  },
  {
    // статус книги
    statusTranslated: 'Translated',
    statusAttention: 'Needs repair',
    statusPartial: 'Incomplete',
    statusStale: 'Translation outdated',
    statusUntranslated: 'Not translated',
    // статус задачи
    statusQueued: 'Queued',
    statusRunning: 'Running',
    statusStopping: 'Stopping',
    statusDone: 'Done',
    statusCancelled: 'Cancelled',
    statusError: 'Error',
    // стадия задачи
    stageTranslate: 'Translate',
    stageAudit: 'Audit',
    stageFix: 'Repair',
    stageMemory: 'Memory',
    stageBookMemory: 'Book memory',
    // размер файла
    bytesZero: '0 B',
    bytesKb: '{value} KB',
    bytesMb: '{value} MB',
    bytesGb: '{value} GB',
    // длительность
    etaHours: '{h} h {m} min',
    etaMinutes: '{m} min {s} s',
    etaSeconds: '{s} s',
  },
)
