package org.laoshi.app

import com.github.houbb.pinyin.util.PinyinHelper

/** Hanzi → pinyin with tone marks (word-aware, so 银行 reads yín háng). */
object Pinyin {
    fun of(text: String): String = try {
        PinyinHelper.toPinyin(text)
            .replace(Regex("\\s+([，。！？、,.!?])"), "$1")
            .trim()
    } catch (e: Throwable) {
        ""
    }
}
