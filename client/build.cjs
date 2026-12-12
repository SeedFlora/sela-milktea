const path=require('node:path')
process.chdir(__dirname)
require('esbuild').buildSync({
  entryPoints:['chart.js','scene.js'],bundle:true,format:'esm',minify:true,
  outdir:'../site/assets',target:'es2021',legalComments:'eof',
  nodePaths:process.env.NODE_PATH?.split(path.delimiter)||[]
})
