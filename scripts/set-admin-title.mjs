import { readFile, writeFile } from 'node:fs/promises'

const adminIndexPath = new URL('../public/admin/index.html', import.meta.url)
const adminIndex = await readFile(adminIndexPath, 'utf8')
const titlePattern = /<title>[\s\S]*?<\/title>/i

if (!titlePattern.test(adminIndex)) {
	throw new Error(`Could not find a title element in ${adminIndexPath.pathname}`)
}

await writeFile(
	adminIndexPath,
	adminIndex.replace(titlePattern, '<title>HôGOUDO - Administration panel</title>')
)
