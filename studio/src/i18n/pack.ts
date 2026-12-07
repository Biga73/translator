// Типизированный минимум локализации: словарь ru и словарь en с одинаковым
// набором ключей. Лишнего ключа в en не существует для компилятора, недостающий
// — ошибка. Локализуются только надписи интерфейса; строки, приходящие из
// пайплайна (журнал задачи, тексты ошибок), переводу здесь не подлежат.

export type Lang = 'ru' | 'en'
export type Params = Record<string, string | number>
export type Msg = string | ((params: Params) => string)
export type Pack<T extends Record<string, Msg>> = { ru: T; en: Record<keyof T, Msg> }

export function makePack<T extends Record<string, Msg>>(ru: T, en: Record<keyof T, Msg>): Pack<T> {
  return { ru, en }
}

export function interpolate(text: string, params?: Params): string {
  if (!params) return text
  return text.replace(/\{(\w+)\}/g, (whole, name: string) =>
    name in params ? String(params[name]) : whole,
  )
}

/** Русские формы: «1 замечание / 2 замечания / 5 замечаний». */
export function ruPlural(n: number | string, one: string, few: string, many: string): string {
  const count = Number(n)
  const ten = count % 10
  const hundred = count % 100
  if (ten === 1 && hundred !== 11) return one
  if (ten >= 2 && ten <= 4 && (hundred < 10 || hundred >= 20)) return few
  return many
}

export function enPlural(n: number | string, one: string, many: string): string {
  return Math.abs(Number(n)) === 1 ? one : many
}

export function translate(pack: Pack<Record<string, Msg>>, lang: string, key: string, params?: Params): string {
  const table = lang === 'en' ? pack.en : pack.ru
  const message = table[key] ?? pack.ru[key]
  if (message === undefined) return key
  return typeof message === 'function' ? message(params ?? {}) : interpolate(message, params)
}

// Текущий язык дублируется в модульную переменную, чтобы обычные функции
// (formatDuration, подписи стадий задачи) локализовались без превращения в хук:
// вызываются они во время рендера компонента, подписанного на контекст.
let currentLang: Lang = 'ru'

export function setActiveLang(lang: Lang): void {
  currentLang = lang
}

export function activeLang(): Lang {
  return currentLang
}

export function pick(pack: Pack<Record<string, Msg>>, key: string, params?: Params): string {
  return translate(pack, currentLang, key, params)
}
