import { ReactNode, createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react'
import { Lang, Msg, Params, setActiveLang, translate } from './pack'
import { common } from './common'
import { shell } from './shell'
import { kit } from './kit'
import { queue } from './queue'
import { memory } from './memory'
import { translate as translateNs } from './translate'
import { models } from './models'
import { quality } from './quality'
import { book } from './book'
import { library } from './library'

export const packs = { common, shell, kit, queue, memory, translate: translateNs, models, quality, book, library }

export type Namespace = keyof typeof packs
type KeyOf<N extends Namespace> = keyof (typeof packs)[N]['ru'] & string
export type Translator<N extends Namespace> = (key: KeyOf<N>, params?: Params) => string

export type { Lang }

export const LANGS: Lang[] = ['ru', 'en']
export const STORAGE_KEY = 'translator.studio.lang'

function initialLang(): Lang {
  try {
    return window.localStorage.getItem(STORAGE_KEY) === 'en' ? 'en' : 'ru'
  } catch {
    return 'ru'
  }
}

const startLang = initialLang()
setActiveLang(startLang)

type LangContextValue = { lang: Lang; setLang: (next: Lang) => void }

const LangContext = createContext<LangContextValue>({ lang: 'ru', setLang: () => undefined })

export function I18nProvider({ children }: { children: ReactNode }) {
  const [lang, setLang] = useState<Lang>(startLang)
  // Синхронно во время рендера, а не в эффекте: pick-хелперы (formatDuration,
  // statusMeta, genderLabel) читают модульную переменную в этом же рендере.
  // Эффект выполняется после коммита и сам не вызывает перерисовку — после
  // переключения языка такие подписи оставались на прежнем языке до ближайшего
  // стороннего обновления, а на тихой странице без опроса застревали надолго.
  setActiveLang(lang)

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEY, lang)
    } catch {
      // pywebview может блокировать хранилище: выбор просто не запомнится
    }
    document.documentElement.lang = lang
  }, [lang])

  const value = useMemo(() => ({ lang, setLang }), [lang])
  return <LangContext.Provider value={value}>{children}</LangContext.Provider>
}

export function useLang(): LangContextValue {
  return useContext(LangContext)
}

export function useT<N extends Namespace>(namespace: N): Translator<N> {
  const { lang } = useContext(LangContext)
  const pack = packs[namespace] as unknown as { ru: Record<string, Msg>; en: Record<string, Msg> }
  return useCallback((key, params) => translate(pack, lang, String(key), params) as string, [lang, pack])
}

/** Числа по локализации: русское разделение пробелами, английское запятыми. */
export function useNumberFormatter(): (value: number) => string {
  const { lang } = useLang()
  const locale = lang === 'ru' ? 'ru-RU' : 'en-US'
  return useCallback((value: number) => value.toLocaleString(locale), [locale])
}

export function LangSwitch({ className = '' }: { className?: string }) {
  const { lang, setLang } = useLang()
  const t = useT('shell')
  return (
    <div
      className={`inline-flex items-center gap-0.5 rounded-lg border border-white/[0.07] bg-white/[0.03] p-0.5 ${className}`}
      role="group"
      aria-label={t('languageLabel')}
    >
      {LANGS.map((option) => (
        <button
          key={option}
          onClick={() => setLang(option)}
          aria-pressed={lang === option}
          className={
            lang === option
              ? 'rounded-[6px] bg-white/[0.09] px-1.5 py-0.5 text-[9.5px] font-semibold uppercase tracking-[0.08em] text-slate-200'
              : 'rounded-[6px] px-1.5 py-0.5 text-[9.5px] font-semibold uppercase tracking-[0.08em] text-slate-600 transition hover:text-slate-400'
          }
        >
          {option}
        </button>
      ))}
    </div>
  )
}
